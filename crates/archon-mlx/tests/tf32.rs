//! TF32 is a process-wide MLX setting, so this lives in its own test binary.
//! Default: off (operator contract holds). Opt-in on a NAX GPU must be caught
//! by the f32 matmul conformance cases — proof the default is load-bearing.

use archon_conformance::Rng;
use archon_conformance::backend::{self, Case, Input, Op, tol_for};
use archon_core::DType;
use archon_mlx::Mlx;

#[test]
fn tf32_is_opt_in_and_detected() {
    let mut rng = Rng::new(11);
    let cases = vec![Case {
        name: "matmul f32 (8,256)@(256,8)".into(),
        op: Op::Matmul,
        inputs: vec![
            Input::random(&mut rng, &[8, 256], DType::F32, -1.0, 1.0),
            Input::random(&mut rng, &[256, 8], DType::F32, -1.0, 1.0),
        ],
        tol: tol_for(DType::F32),
    }];

    assert!(!archon_mlx::tf32_enabled().unwrap());
    backend::check_cases::<Mlx>("mlx default", &cases).assert_ok();

    archon_mlx::set_tf32(true).unwrap();
    assert!(archon_mlx::tf32_enabled().unwrap());
    let report = backend::check_cases::<Mlx>("mlx tf32", &cases);
    println!("{}", report.details());
    let nax = archon_mlx::device_info().unwrap().nax();
    assert_eq!(!report.is_ok(), nax, "TF32 should only change results on NAX GPUs");

    archon_mlx::set_tf32(false).unwrap();
    backend::check_cases::<Mlx>("mlx default again", &cases).assert_ok();
}
