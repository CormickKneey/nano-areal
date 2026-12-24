use std::ffi::{CStr, CString, c_char, c_int};

use archon_core::Result;
use archon_mlx_sys as sys;

use crate::ffi::{TF32, check, err, get_config, init, set_config, stream};

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DeviceInfo {
    pub name: String,
    pub architecture: String,
    pub memory_size: usize,
    pub max_recommended_working_set_size: usize,
    pub max_buffer_length: usize,
}

impl DeviceInfo {
    pub fn gpu_generation(&self) -> Option<u32> {
        let rest = self.architecture.strip_prefix("applegpu_g")?;
        let digits: String = rest.chars().take_while(char::is_ascii_digit).collect();
        digits.parse().ok()
    }

    pub fn nax(&self) -> bool {
        let pro = self.architecture.ends_with('p');
        self.gpu_generation().is_some_and(|g| g >= if pro { 18 } else { 17 })
    }
}

pub fn metal_available() -> bool {
    init();
    let mut ok = false;
    unsafe { sys::mlx_metal_is_available(&mut ok) };
    ok
}

pub fn device_info() -> Result<DeviceInfo> {
    init();
    unsafe {
        let dev = sys::mlx_device_new_type(sys::mlx_device_type_::MLX_GPU, 0);
        let mut info = sys::mlx_device_info_new();
        let rc = sys::mlx_device_info_get(&mut info, dev);
        let get = |info: sys::mlx_device_info| -> Result<DeviceInfo> {
            check(rc, "device_info")?;
            let string = |key: &str| -> Result<String> {
                let k = CString::new(key).unwrap();
                let mut v: *const c_char = std::ptr::null();
                check(sys::mlx_device_info_get_string(&mut v, info, k.as_ptr()), key)?;
                if v.is_null() {
                    return Err(err(format!("device_info: no {key}")));
                }
                Ok(CStr::from_ptr(v).to_string_lossy().into_owned())
            };
            let size = |key: &str| -> Result<usize> {
                let k = CString::new(key).unwrap();
                let mut v = 0usize;
                check(sys::mlx_device_info_get_size(&mut v, info, k.as_ptr()), key)?;
                Ok(v)
            };
            Ok(DeviceInfo {
                name: string("device_name")?,
                architecture: string("architecture")?,
                memory_size: size("memory_size")?,
                max_recommended_working_set_size: size("max_recommended_working_set_size")?,
                max_buffer_length: size("max_buffer_length")?,
            })
        };
        let out = get(info);
        sys::mlx_device_info_free(info);
        sys::mlx_device_free(dev);
        out
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct MemoryStats {
    pub active: usize,
    pub peak: usize,
    pub cache: usize,
}

pub fn memory_stats() -> Result<MemoryStats> {
    init();
    let mut m = MemoryStats::default();
    unsafe {
        check(sys::mlx_get_active_memory(&mut m.active), "get_active_memory")?;
        check(sys::mlx_get_peak_memory(&mut m.peak), "get_peak_memory")?;
        check(sys::mlx_get_cache_memory(&mut m.cache), "get_cache_memory")?;
    }
    Ok(m)
}

pub fn reset_peak_memory() -> Result<()> {
    init();
    check(unsafe { sys::mlx_reset_peak_memory() }, "reset_peak_memory")
}

pub fn clear_cache() -> Result<()> {
    init();
    check(unsafe { sys::mlx_clear_cache() }, "clear_cache")
}

pub fn set_memory_limit(bytes: usize) -> Result<usize> {
    init();
    let mut prev = 0;
    check(unsafe { sys::mlx_set_memory_limit(&mut prev, bytes) }, "set_memory_limit")?;
    Ok(prev)
}

pub fn set_cache_limit(bytes: usize) -> Result<usize> {
    init();
    let mut prev = 0;
    check(unsafe { sys::mlx_set_cache_limit(&mut prev, bytes) }, "set_cache_limit")?;
    Ok(prev)
}

pub fn synchronize() -> Result<()> {
    check(unsafe { sys::mlx_synchronize(stream()) }, "synchronize")
}

pub fn set_tf32(enabled: bool) -> Result<()> {
    init();
    set_config(TF32, enabled as c_int)
}

pub fn tf32_enabled() -> Result<bool> {
    init();
    Ok(get_config(TF32, 0)? != 0)
}

pub fn mlx_version() -> Result<String> {
    init();
    unsafe {
        let mut s = sys::mlx_string_new();
        let rc = sys::mlx_version(&mut s);
        let out =
            check(rc, "mlx_version").map(|_| CStr::from_ptr(sys::mlx_string_data(s)).to_string_lossy().into_owned());
        sys::mlx_string_free(s);
        out
    }
}
