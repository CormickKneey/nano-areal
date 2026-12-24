use archon_conformance::Composed;
use archon_core::Backend;
use archon_mlx::Mlx;
use archon_reference::Reference;
use clap::ValueEnum;

#[derive(Copy, Clone, Debug, PartialEq, Eq, ValueEnum)]
pub enum BackendKind {
    #[value(help = "CPU oracle (f64 accumulation, slow; the executable spec)")]
    Reference,
    #[value(help = "MLX on the Metal GPU")]
    Mlx,
}

impl BackendKind {
    pub fn batch_invariant(self) -> bool {
        matches!(self, Self::Reference)
    }
}

pub trait WithBackend {
    type Output;
    fn run<B: Backend>(self) -> Self::Output;
}

pub fn dispatch<V: WithBackend>(kind: BackendKind, composed: bool, v: V) -> V::Output {
    match (kind, composed) {
        (BackendKind::Reference, false) => v.run::<Reference>(),
        (BackendKind::Reference, true) => v.run::<Composed<Reference>>(),
        (BackendKind::Mlx, false) => v.run::<Mlx>(),
        (BackendKind::Mlx, true) => v.run::<Composed<Mlx>>(),
    }
}
