//! `archon-train`: training on the serving model.
//!
//! * [`grad`] — [`Grad<B>`](grad::Grad), reverse-mode autodiff as a backend
//!   wrapper: the same model code serves (no tape) and trains (under a
//!   [`Tape`](grad::Tape)).
//! * [`lora`] — LoRA adapters over a model's adapter sites, PEFT on disk.
//! * [`loss`] — GRPO / CISPO / GSPO / DrGRPO with analytic `dL/dlogprob`
//!   (an exact port of v0.2's losses and their contract tests).
//! * [`optim`] — AdamW and global-norm clipping (PyTorch semantics).
//! * [`store`] — [`PackedCausal`](store::PackedCausal), the training
//!   attention store.
//! * [`trainer`] — [`Trainer`](trainer::Trainer): checkpointed policy
//!   gradient steps whose logprobs are the engine's.

pub mod grad;
pub mod lora;
pub mod loss;
pub mod optim;
pub mod store;
pub mod trainer;

pub use grad::{GTensor, Grad, Gradients, ParamId, Tape, lift, lower};
pub use lora::{Lora, LoraConfig, LoraPair};
pub use loss::{LossConfig, LossKind, LossStats};
pub use optim::{AdamW, AdamWConfig, OptimStats};
pub use store::PackedCausal;
pub use trainer::{Accumulation, LossGrads, Sample, StepReport, StepTiming, TrainConfig, Trainer};
