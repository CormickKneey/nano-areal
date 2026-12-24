#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub enum RlFlaw {
    #[default]
    None,
    NoStaleFilter,
    KeepTruncatedReward,
}

#[cfg(feature = "flaws")]
thread_local! {
    static FLAW: std::cell::Cell<RlFlaw> = const { std::cell::Cell::new(RlFlaw::None) };
}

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
