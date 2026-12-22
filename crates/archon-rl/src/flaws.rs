//! Deliberately broken RL contracts (`flaws` feature): the rl suite must
//! catch each. Thread-local, like the train crate's gradient flaws.

#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub enum RlFlaw {
    #[default]
    None,
    /// The buffer hands out stale (and future) groups.
    NoStaleFilter,
    /// A truncated trajectory keeps its reward under `Truncation::ZeroReward`.
    KeepTruncatedReward,
}

#[cfg(feature = "flaws")]
thread_local! {
    static FLAW: std::cell::Cell<RlFlaw> = const { std::cell::Cell::new(RlFlaw::None) };
}

/// Activate `flaw` on this thread (no-op without the `flaws` feature).
pub fn set_flaw(flaw: RlFlaw) {
    #[cfg(feature = "flaws")]
    FLAW.with(|f| f.set(flaw));
    #[cfg(not(feature = "flaws"))]
    let _ = flaw;
}

pub(crate) fn active(flaw: RlFlaw) -> bool {
    #[cfg(feature = "flaws")]
    return FLAW.with(|f| f.get()) == flaw;
    #[cfg(not(feature = "flaws"))]
    {
        let _ = flaw;
        false
    }
}
