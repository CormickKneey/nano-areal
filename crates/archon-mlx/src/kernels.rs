//! Custom Metal kernels through `mlx::fast::metal_kernel`: a static
//! [`Spec`] (names, source body, header), a per-thread cache of compiled
//! kernels and [`Spec::launch`]. MLX generates the signature from the inputs
//! (adding `<name>_shape` / `_strides` / `_ndim` when the body mentions
//! them), prepends its Metal utilities (`elem_to_loc`, ..) and caches the
//! compiled library per (name, source hash, template arguments).

use std::cell::RefCell;
use std::collections::HashMap;
use std::ffi::{CStr, CString, c_char, c_int};

use archon_core::{DType, Result};
use archon_mlx_sys as sys;

use crate::ffi::{self, Array, VecArray, check, dims, err, to_mlx};

/// A kernel definition. `name` must be unique per source.
pub(crate) struct Spec {
    pub name: &'static str,
    pub inputs: &'static [&'static str],
    pub outputs: &'static [&'static str],
    /// Kernel body (MLX writes the signature).
    pub source: &'static str,
    /// Code placed before the signature (helper functions).
    pub header: &'static str,
    /// Copy non-row-contiguous inputs before the launch. When false the body
    /// must index through `<name>_strides`.
    pub row_contiguous: bool,
}

/// A template argument of the generated kernel.
#[derive(Copy, Clone, Debug)]
pub(crate) enum TArg {
    Type(&'static CStr, DType),
    Int(&'static CStr, i32),
}

/// One launch: output shapes/dtypes, grid and threadgroup sizes in threads
/// (`dispatchThreads`, so the grid need not be a multiple of the group).
pub(crate) struct Launch<'a> {
    pub outputs: &'a [(&'a [usize], DType)],
    pub grid: [usize; 3],
    pub threadgroup: [usize; 3],
    pub template: &'a [TArg],
}

impl Spec {
    pub(crate) fn launch(&'static self, inputs: &[&Array], l: Launch<'_>) -> Result<Vec<Array>> {
        debug_assert_eq!(inputs.len(), self.inputs.len(), "{}: input count", self.name);
        debug_assert_eq!(l.outputs.len(), self.outputs.len(), "{}: output count", self.name);
        let config = Config::new()?;
        let c = config.0;
        let grid = dims(&l.grid)?;
        let group = dims(&l.threadgroup)?;
        // SAFETY: `config` is live; shapes and names outlive the calls and are copied by mlx-c.
        unsafe {
            for (shape, dt) in l.outputs {
                let shape = dims(shape)?;
                check(
                    sys::mlx_fast_metal_kernel_config_add_output_arg(c, shape.as_ptr(), shape.len(), to_mlx(*dt)),
                    "kernel output",
                )?;
            }
            check(sys::mlx_fast_metal_kernel_config_set_grid(c, grid[0], grid[1], grid[2]), "kernel grid")?;
            check(
                sys::mlx_fast_metal_kernel_config_set_thread_group(c, group[0], group[1], group[2]),
                "kernel threadgroup",
            )?;
            for arg in l.template {
                let rc = match *arg {
                    TArg::Type(name, dt) => {
                        sys::mlx_fast_metal_kernel_config_add_template_arg_dtype(c, name.as_ptr(), to_mlx(dt))
                    }
                    TArg::Int(name, v) => {
                        sys::mlx_fast_metal_kernel_config_add_template_arg_int(c, name.as_ptr(), v as c_int)
                    }
                };
                check(rc, "kernel template arg")?;
            }
        }
        let inputs = VecArray::new(inputs);
        let mut outputs = VecArray::empty();
        CACHE.with(|cache| -> Result<()> {
            let mut cache = cache.borrow_mut();
            let kernel = cache.entry(self.name).or_insert_with(|| Kernel::new(self));
            let kernel = kernel.as_ref().map_err(|e| err(format!("{} kernel: {e}", self.name)))?;
            // SAFETY: live kernel, inputs and config; writes the output vector.
            check(
                unsafe {
                    sys::mlx_fast_metal_kernel_apply(outputs.raw_mut(), kernel.0, inputs.raw(), c, ffi::stream())
                },
                self.name,
            )
        })?;
        (0..self.outputs.len()).map(|i| outputs.get(i)).collect()
    }
}

thread_local! {
    static CACHE: RefCell<HashMap<&'static str, std::result::Result<Kernel, String>>> = RefCell::new(HashMap::new());
}

struct Kernel(sys::mlx_fast_metal_kernel);

impl Kernel {
    fn new(spec: &Spec) -> std::result::Result<Self, String> {
        ffi::init();
        let (inputs, outputs) = (StringVec::new(spec.inputs), StringVec::new(spec.outputs));
        let cstr = |s: &str| CString::new(s).map_err(|e| e.to_string());
        let (name, source, header) = (cstr(spec.name)?, cstr(spec.source)?, cstr(spec.header)?);
        // SAFETY: NUL-terminated strings and live string vectors, all copied by mlx-c.
        let raw = unsafe {
            sys::mlx_fast_metal_kernel_new(
                name.as_ptr(),
                inputs.0,
                outputs.0,
                source.as_ptr(),
                header.as_ptr(),
                spec.row_contiguous,
                false,
            )
        };
        if raw.ctx.is_null() { Err("mlx_fast_metal_kernel_new failed".into()) } else { Ok(Self(raw)) }
    }
}

impl Drop for Kernel {
    fn drop(&mut self) {
        // SAFETY: we own this handle.
        unsafe { sys::mlx_fast_metal_kernel_free(self.0) };
    }
}

struct Config(sys::mlx_fast_metal_kernel_config);

impl Config {
    fn new() -> Result<Self> {
        ffi::init();
        // SAFETY: allocates a config.
        let raw = unsafe { sys::mlx_fast_metal_kernel_config_new() };
        if raw.ctx.is_null() { Err(err("mlx_fast_metal_kernel_config_new failed")) } else { Ok(Self(raw)) }
    }
}

impl Drop for Config {
    fn drop(&mut self) {
        // SAFETY: we own this handle.
        unsafe { sys::mlx_fast_metal_kernel_config_free(self.0) };
    }
}

struct StringVec(sys::mlx_vector_string);

impl StringVec {
    fn new(list: &[&str]) -> Self {
        let owned: Vec<CString> = list.iter().map(|s| CString::new(*s).expect("no NUL in kernel names")).collect();
        let mut ptrs: Vec<*const c_char> = owned.iter().map(|s| s.as_ptr()).collect();
        // SAFETY: `ptrs` holds `len` NUL-terminated strings; mlx-c copies them.
        Self(unsafe { sys::mlx_vector_string_new_data(ptrs.as_mut_ptr(), ptrs.len()) })
    }
}

impl Drop for StringVec {
    fn drop(&mut self) {
        // SAFETY: we own this handle.
        unsafe { sys::mlx_vector_string_free(self.0) };
    }
}
