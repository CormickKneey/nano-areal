use std::cell::RefCell;
use std::collections::HashMap;
use std::ffi::{CStr, CString, c_char, c_int};

use archon_core::{DType, Result};
use archon_mlx_sys as sys;

use crate::ffi::{self, Array, VecArray, check, dims, err, to_mlx};

pub(crate) struct Spec {
    pub name: &'static str,
    pub inputs: &'static [&'static str],
    pub outputs: &'static [&'static str],
    pub source: &'static str,
    pub header: &'static str,
    pub row_contiguous: bool,
}

#[derive(Copy, Clone, Debug)]
pub(crate) enum TArg {
    Type(&'static CStr, DType),
    Int(&'static CStr, i32),
}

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
        unsafe { sys::mlx_fast_metal_kernel_free(self.0) };
    }
}

struct Config(sys::mlx_fast_metal_kernel_config);

impl Config {
    fn new() -> Result<Self> {
        ffi::init();
        let raw = unsafe { sys::mlx_fast_metal_kernel_config_new() };
        if raw.ctx.is_null() { Err(err("mlx_fast_metal_kernel_config_new failed")) } else { Ok(Self(raw)) }
    }
}

impl Drop for Config {
    fn drop(&mut self) {
        unsafe { sys::mlx_fast_metal_kernel_config_free(self.0) };
    }
}

struct StringVec(sys::mlx_vector_string);

impl StringVec {
    fn new(list: &[&str]) -> Self {
        let owned: Vec<CString> = list.iter().map(|s| CString::new(*s).expect("no NUL in kernel names")).collect();
        let mut ptrs: Vec<*const c_char> = owned.iter().map(|s| s.as_ptr()).collect();
        Self(unsafe { sys::mlx_vector_string_new_data(ptrs.as_mut_ptr(), ptrs.len()) })
    }
}

impl Drop for StringVec {
    fn drop(&mut self) {
        unsafe { sys::mlx_vector_string_free(self.0) };
    }
}
