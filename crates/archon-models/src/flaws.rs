//! Deliberately broken model variants (`flaws` feature, tests only): the
//! conformance suites must catch each one (`archon-conformance/tests/flaws.rs`).

use std::cell::Cell;

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum ModelFlaw {
    None,
    /// Qwen2.5-Omni TMRoPE without the audio/video interleave: each chunk of
    /// a video with a soundtrack continues from the previous chunk instead of
    /// all chunks sharing the video's start position.
    OmniSequentialTmrope,
    /// Qwen2.5-Omni audio encoder without the chunk mask: every clip's frames
    /// attend across all of its `2 * n_window` chunks.
    OmniAudioFullAttention,
}

thread_local! {
    static FLAW: Cell<ModelFlaw> = const { Cell::new(ModelFlaw::None) };
}

/// Inject a flaw on this thread.
pub fn set_flaw(f: ModelFlaw) {
    FLAW.with(|c| c.set(f));
}

pub(crate) fn flaw() -> ModelFlaw {
    FLAW.with(|c| c.get())
}
