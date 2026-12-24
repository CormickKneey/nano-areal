pub mod backend;
pub mod engine;
pub mod grad;
pub mod kv;
pub mod model;
pub mod processor;
mod report;
pub mod rl;
mod rng;
pub mod train;
mod wrap;

pub use archon_core;
pub use report::{Check, Report, Tol};
pub use rng::Rng;
pub use wrap::Composed;

pub fn fixture_dir(name: &str) -> std::path::PathBuf {
    std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../fixtures").join(name)
}
