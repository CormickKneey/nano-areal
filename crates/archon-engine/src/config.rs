#[derive(Clone, Debug)]
pub struct EngineConfig {
    pub block_size: usize,
    pub kv_cache_bytes: usize,
    pub num_blocks: Option<usize>,
    pub max_num_seqs: usize,
    pub max_batched_tokens: usize,
    pub max_model_len: Option<usize>,
    pub max_encoder_tokens: usize,
    pub encoder_cache_bytes: usize,
    pub prefix_caching: bool,
    pub seed: u64,
    pub extra_eos: Vec<u32>,
    #[cfg(feature = "flaws")]
    #[doc(hidden)]
    pub flaw: Flaw,
}

impl Default for EngineConfig {
    fn default() -> Self {
        Self {
            block_size: 16,
            kv_cache_bytes: 2 << 30,
            num_blocks: None,
            max_num_seqs: 16,
            max_batched_tokens: 2048,
            max_model_len: None,
            max_encoder_tokens: 2048,
            encoder_cache_bytes: 512 << 20,
            prefix_caching: true,
            seed: 0,
            extra_eos: Vec::new(),
            #[cfg(feature = "flaws")]
            flaw: Flaw::None,
        }
    }
}

#[doc(hidden)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub enum Flaw {
    #[default]
    None,
    PrefixIgnoresMedia,
    RngBySlot,
    LeakOnPreempt,
    SamplesPlaceholders,
}

impl EngineConfig {
    #[inline]
    pub(crate) fn has(&self, flaw: Flaw) -> bool {
        #[cfg(feature = "flaws")]
        return self.flaw == flaw;
        #[cfg(not(feature = "flaws"))]
        {
            let _ = flaw;
            false
        }
    }
}
