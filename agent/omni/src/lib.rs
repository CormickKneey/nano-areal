pub mod synth;
pub mod tasks;

pub use synth::{Rng, SAMPLE_RATE, Track, solid_frame, write_wav};
pub use tasks::{
    AvQa, AvQaTasks, ChoiceWithPicks, DEFAULT_INSTRUCTION, Kind, PALETTE, PerKindEval, PromptStyle, SynthConfig,
    TEST_SEED, merge,
};
