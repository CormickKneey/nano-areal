//! omni-rl: full-modal RL on archon for Qwen2.5-Omni.
//!
//! Synthetic, deterministic, verifiable multiple-choice tasks over audio and
//! audio-video (`seed -> clip, question, options, answer letter`), rendered
//! with the checkpoint's own processor (log-mel, video frames, TMRoPE
//! interleave of a video's soundtrack) and scored by
//! [`archon_rl::ChoiceMatch`] on `<answer>X</answer>`:
//!
//! * [`Kind::Count`] — how many beeps (1–5) are in a noisy clip;
//! * [`Kind::Pitch`] — which of three tones is highest (or all the same);
//! * [`Kind::Sync`] — a video of three solid colors in 2 s segments (one per
//!   TMRoPE chunk) with one beep on its soundtrack: which color is on screen
//!   when the beep sounds. Needs both the frames and the audio, in time.
//!
//! [`AvQaTasks`] is an [`archon_rl::Tasks`] (train seeds from 0, test seeds
//! from [`TEST_SEED`]) whose training groups rotate the options so every
//! letter is right once per group of 4; [`ChoiceWithPicks`] also reports the
//! chosen letter; [`PerKindEval`] reports accuracy per family.

pub mod synth;
pub mod tasks;

pub use synth::{Rng, SAMPLE_RATE, Track, solid_frame, write_wav};
pub use tasks::{
    AvQa, AvQaTasks, ChoiceWithPicks, DEFAULT_INSTRUCTION, Kind, PALETTE, PerKindEval, PromptStyle, SynthConfig,
    TEST_SEED, merge,
};
