use archon_core::{Backend, BinaryOp, HostData};
use archon_mlx::{DeviceInfo, Mlx};

fn device(architecture: &str) -> DeviceInfo {
    DeviceInfo {
        name: "Apple M".into(),
        architecture: architecture.into(),
        memory_size: 1,
        max_recommended_working_set_size: 1,
        max_buffer_length: 1,
    }
}

#[test]
fn the_default_device_is_an_apple_gpu_with_memory() {
    assert!(archon_mlx::metal_available());
    let info = archon_mlx::device_info().unwrap();
    assert!(info.architecture.starts_with("applegpu_g"), "{info:?}");
    assert!(info.gpu_generation().is_some(), "{info:?}");
    assert!(!info.name.is_empty());
    assert!(info.memory_size > 0 && info.max_recommended_working_set_size > 0 && info.max_buffer_length > 0);
    assert!(info.max_recommended_working_set_size <= info.memory_size, "{info:?}");
    assert_eq!(archon_mlx::device_info().unwrap(), info);
}

#[test]
fn gpu_generation_and_nax_follow_the_architecture_string() {
    let cases = [
        ("applegpu_g16s", Some(16), false),
        ("applegpu_g16p", Some(16), false),
        ("applegpu_g17g", Some(17), true),
        ("applegpu_g17p", Some(17), false),
        ("applegpu_g18p", Some(18), true),
        ("applegpu_g18s", Some(18), true),
        ("applegpu_g", None, false),
        ("intelgpu_g20", None, false),
        ("", None, false),
    ];
    for (arch, generation, nax) in cases {
        let d = device(arch);
        assert_eq!((d.gpu_generation(), d.nax()), (generation, nax), "{arch}");
    }
}

#[test]
fn memory_accounting_tracks_allocations_and_limits_round_trip() {
    let before = archon_mlx::memory_stats().unwrap();
    assert!(before.peak >= before.active, "{before:?}");
    let bytes = 16 << 20;
    let ones = Mlx::from_host(HostData::F32(&vec![1.0; bytes / 4]), &[bytes / 4]).unwrap();
    let t = Mlx::binary(BinaryOp::Add, &ones, &ones).unwrap();
    Mlx::eval(&[&t]).unwrap();
    drop(ones);
    let live = archon_mlx::memory_stats().unwrap();
    assert!(live.active >= bytes && live.peak >= live.active, "{live:?}");
    drop(t);
    archon_mlx::synchronize().unwrap();
    archon_mlx::clear_cache().unwrap();
    assert_eq!(archon_mlx::memory_stats().unwrap().cache, 0);
    archon_mlx::reset_peak_memory().unwrap();
    assert!(archon_mlx::memory_stats().unwrap().peak < live.peak);

    let memory = archon_mlx::set_memory_limit(1 << 30).unwrap();
    assert_eq!(archon_mlx::set_memory_limit(memory).unwrap(), 1 << 30);
    let cache = archon_mlx::set_cache_limit(1 << 20).unwrap();
    assert_eq!(archon_mlx::set_cache_limit(cache).unwrap(), 1 << 20);
}

#[test]
fn tf32_is_off_by_default() {
    assert!(!archon_mlx::tf32_enabled().unwrap());
}

#[test]
fn the_linked_mlx_reports_a_dotted_version() {
    let v = archon_mlx::mlx_version().unwrap();
    let parts: Vec<&str> = v.split('.').collect();
    assert!(parts.len() >= 3, "{v}");
    assert!(parts[..2].iter().all(|p| !p.is_empty() && p.chars().all(|c| c.is_ascii_digit())), "{v}");
}
