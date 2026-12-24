use std::cell::RefCell;
use std::ffi::{CStr, c_char, c_int, c_void};
use std::fmt;
use std::ptr;
use std::sync::Once;

use archon_core::{DType, Error, Result};
use archon_mlx_sys as sys;

pub(crate) const NAME: &str = "mlx";

thread_local! {
    static LAST_ERROR: RefCell<Option<String>> = const { RefCell::new(None) };
    static STREAM: Stream = Stream::default_gpu();
}

unsafe extern "C" fn on_error(msg: *const c_char, _data: *mut c_void) {
    let msg = if msg.is_null() {
        "unknown MLX error".to_owned()
    } else {
        unsafe { CStr::from_ptr(msg) }.to_string_lossy().into_owned()
    };
    let _ = LAST_ERROR.try_with(|e| *e.borrow_mut() = Some(msg));
}

pub(crate) fn init() {
    static INIT: Once = Once::new();
    INIT.call_once(|| {
        unsafe { sys::mlx_set_error_handler(Some(on_error), ptr::null_mut(), None) };
        set_config(TF32, 0).expect("MLX config update");
    });
}

pub(crate) const TF32: &CStr = c"MLX_ENABLE_TF32";

pub(crate) fn set_config(name: &CStr, val: c_int) -> Result<()> {
    check(unsafe { sys::archon_mlx_config_update(name.as_ptr(), val) }, "config update")
}

pub(crate) fn get_config(name: &CStr, default: c_int) -> Result<c_int> {
    let mut v = default;
    check(unsafe { sys::archon_mlx_config_get(&mut v, name.as_ptr(), default) }, "config get")?;
    Ok(v)
}

pub(crate) fn err(msg: impl fmt::Display) -> Error {
    Error::Backend { backend: NAME, msg: msg.to_string() }
}

fn take_error(what: &str) -> Error {
    let msg = LAST_ERROR.with(|e| e.borrow_mut().take()).unwrap_or_else(|| "unknown error".to_owned());
    err(format!("{what}: {msg}"))
}

pub(crate) fn check(rc: c_int, what: &str) -> Result<()> {
    if rc == 0 { Ok(()) } else { Err(take_error(what)) }
}

struct Stream(sys::mlx_stream);

impl Stream {
    fn default_gpu() -> Self {
        init();
        Self(unsafe { sys::mlx_default_gpu_stream_new() })
    }
}

impl Drop for Stream {
    fn drop(&mut self) {
        unsafe { sys::mlx_stream_free(self.0) };
    }
}

pub(crate) fn stream() -> sys::mlx_stream {
    STREAM.with(|s| s.0)
}

pub struct Array(sys::mlx_array);

unsafe impl Send for Array {}
unsafe impl Sync for Array {}

impl Array {
    pub(crate) fn empty() -> Self {
        init();
        Self(unsafe { sys::mlx_array_new() })
    }

    pub(crate) fn from_raw(raw: sys::mlx_array, what: &str) -> Result<Self> {
        if raw.ctx.is_null() { Err(take_error(what)) } else { Ok(Self(raw)) }
    }

    pub(crate) fn op(what: &str, f: impl FnOnce(*mut sys::mlx_array, sys::mlx_stream) -> c_int) -> Result<Self> {
        let mut out = Self::empty();
        check(f(&mut out.0, stream()), what)?;
        Ok(out)
    }

    pub(crate) fn none() -> sys::mlx_array {
        sys::mlx_array { ctx: ptr::null_mut() }
    }

    pub(crate) fn raw(&self) -> sys::mlx_array {
        self.0
    }

    pub fn shape(&self) -> Vec<usize> {
        unsafe {
            let n = sys::mlx_array_ndim(self.0);
            if n == 0 {
                return Vec::new();
            }
            std::slice::from_raw_parts(sys::mlx_array_shape(self.0), n).iter().map(|&d| d as usize).collect()
        }
    }

    pub fn size(&self) -> usize {
        unsafe { sys::mlx_array_size(self.0) }
    }

    pub(crate) fn mlx_dtype(&self) -> sys::mlx_dtype {
        unsafe { sys::mlx_array_dtype(self.0) }
    }

    pub fn dtype(&self) -> DType {
        from_mlx(self.mlx_dtype())
    }
}

impl Clone for Array {
    fn clone(&self) -> Self {
        let mut out = Self::empty();
        unsafe { sys::mlx_array_set(&mut out.0, self.0) };
        out
    }
}

impl Drop for Array {
    fn drop(&mut self) {
        unsafe { sys::mlx_array_free(self.0) };
    }
}

impl fmt::Debug for Array {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "MlxArray({:?}, {})", self.shape(), self.dtype())
    }
}

pub(crate) struct VecArray(sys::mlx_vector_array);

impl VecArray {
    pub(crate) fn new(arrays: &[&Array]) -> Self {
        let raw: Vec<sys::mlx_array> = arrays.iter().map(|a| a.raw()).collect();
        Self(unsafe { sys::mlx_vector_array_new_data(raw.as_ptr(), raw.len()) })
    }

    pub(crate) fn raw(&self) -> sys::mlx_vector_array {
        self.0
    }
}

impl Array {
    pub(crate) fn raw_mut(&mut self) -> *mut sys::mlx_array {
        &mut self.0
    }
}

impl VecArray {
    pub(crate) fn empty() -> Self {
        init();
        Self(unsafe { sys::mlx_vector_array_new() })
    }

    pub(crate) fn raw_mut(&mut self) -> *mut sys::mlx_vector_array {
        &mut self.0
    }

    #[cfg(test)]
    pub(crate) fn len(&self) -> usize {
        vec_len(self.0)
    }

    pub(crate) fn get(&self, i: usize) -> Result<Array> {
        vec_get(self.0, i)
    }
}

pub(crate) fn vec_len(v: sys::mlx_vector_array) -> usize {
    unsafe { sys::mlx_vector_array_size(v) }
}

pub(crate) fn vec_get(v: sys::mlx_vector_array, i: usize) -> Result<Array> {
    if i >= vec_len(v) {
        return Err(err(format!("vector index {i} out of range")));
    }
    let mut a = Array::empty();
    check(unsafe { sys::mlx_vector_array_get(a.raw_mut(), v, i) }, "vector get")?;
    Ok(a)
}

pub(crate) unsafe fn vec_set(res: *mut sys::mlx_vector_array, arrays: &[&Array]) -> Result<()> {
    let raw: Vec<sys::mlx_array> = arrays.iter().map(|a| a.raw()).collect();
    check(unsafe { sys::mlx_vector_array_set_data(res, raw.as_ptr(), raw.len()) }, "vector set")
}

impl Drop for VecArray {
    fn drop(&mut self) {
        unsafe { sys::mlx_vector_array_free(self.0) };
    }
}

pub(crate) fn to_mlx(dt: DType) -> sys::mlx_dtype {
    use sys::mlx_dtype_::*;
    match dt {
        DType::Bool => MLX_BOOL,
        DType::U8 => MLX_UINT8,
        DType::U32 => MLX_UINT32,
        DType::I32 => MLX_INT32,
        DType::I64 => MLX_INT64,
        DType::F16 => MLX_FLOAT16,
        DType::BF16 => MLX_BFLOAT16,
        DType::F32 => MLX_FLOAT32,
    }
}

fn from_mlx(dt: sys::mlx_dtype) -> DType {
    use sys::mlx_dtype_::*;
    match dt {
        MLX_BOOL => DType::Bool,
        MLX_UINT8 => DType::U8,
        MLX_UINT32 => DType::U32,
        MLX_INT32 => DType::I32,
        MLX_INT64 => DType::I64,
        MLX_FLOAT16 => DType::F16,
        MLX_BFLOAT16 => DType::BF16,
        MLX_FLOAT32 => DType::F32,
        other => panic!("archon-mlx invariant: unexpected MLX dtype {other:?}"),
    }
}

pub(crate) fn dims(shape: &[usize]) -> Result<Vec<c_int>> {
    shape
        .iter()
        .map(|&d| c_int::try_from(d).map_err(|_| Error::shape(format!("dimension {d} exceeds i32 in {shape:?}"))))
        .collect()
}
