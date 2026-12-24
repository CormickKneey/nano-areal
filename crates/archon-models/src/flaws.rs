use std::cell::Cell;

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum ModelFlaw {
    None,
    OmniSequentialTmrope,
    OmniAudioFullAttention,
}

thread_local! {
    static FLAW: Cell<ModelFlaw> = const { Cell::new(ModelFlaw::None) };
}

pub fn set_flaw(f: ModelFlaw) {
    FLAW.with(|c| c.set(f));
}

pub(crate) fn flaw() -> ModelFlaw {
    FLAW.with(|c| c.get())
}
