//! Runtime backend selection.
//!
//! Model and engine code is generic over `B: Backend`; the CLI picks `B` at
//! runtime by handing a [`WithBackend`] visitor to [`dispatch`]. Registering a
//! new backend is one [`BackendKind`] variant plus one arm in [`dispatch`].

use archon_conformance::Composed;
use archon_core::Backend;
use archon_mlx::Mlx;
use archon_reference::Reference;
use clap::ValueEnum;

#[derive(Copy, Clone, Debug, PartialEq, Eq, ValueEnum)]
pub enum BackendKind {
    /// CPU oracle (f64 accumulation, slow; the executable spec).
    Reference,
    /// MLX on the Metal GPU.
    Mlx,
}

impl BackendKind {
    /// Results do not depend on batch composition (bit for bit), so the
    /// engine suite runs in exact mode.
    pub fn batch_invariant(self) -> bool {
        matches!(self, Self::Reference)
    }
}

/// A computation to run once the backend type is known.
pub trait WithBackend {
    type Output;
    fn run<B: Backend>(self) -> Self::Output;
}

/// Run `v` on `kind`. With `composed`, the backend's fused-operator overrides
/// are bypassed and the default compositions over its primitives are used.
pub fn dispatch<V: WithBackend>(kind: BackendKind, composed: bool, v: V) -> V::Output {
    match (kind, composed) {
        (BackendKind::Reference, false) => v.run::<Reference>(),
        (BackendKind::Reference, true) => v.run::<Composed<Reference>>(),
        (BackendKind::Mlx, false) => v.run::<Mlx>(),
        (BackendKind::Mlx, true) => v.run::<Composed<Mlx>>(),
    }
}
