/// Engine knobs (vLLM names where one exists).
#[derive(Clone, Debug)]
pub struct EngineConfig {
    /// Tokens per KV block.
    pub block_size: usize,
    /// KV pool budget in bytes (ignored when `num_blocks` is set).
    pub kv_cache_bytes: usize,
    /// Exact KV pool size in blocks (tests, benchmarks).
    pub num_blocks: Option<usize>,
    /// Running requests per step.
    pub max_num_seqs: usize,
    /// Tokens per step: decodes plus prefill chunks.
    pub max_batched_tokens: usize,
    /// Longest request (prompt + output); defaults to, and is capped by, the
    /// KV pool.
    pub max_model_len: Option<usize>,
    /// Media embedding rows encoded per step; a single larger item still runs
    /// when it is the step's only encode.
    pub max_encoder_tokens: usize,
    /// Encoder output cache budget in bytes (0 disables it).
    pub encoder_cache_bytes: usize,
    /// Share KV blocks between requests with equal prefixes (tokens + media
    /// content + `cache_salt`).
    pub prefix_caching: bool,
    /// Sampling seed of requests that bring none: request `k` (in arrival
    /// order) gets a seed derived from `(seed, k)`.
    pub seed: u64,
    /// Eos tokens beyond the model config's (e.g. `generation_config.json`'s);
    /// like those they end a request unless it sets `ignore_eos`.
    pub extra_eos: Vec<u32>,
    /// A deliberate bug for the conformance flaw tests.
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

/// Deliberately broken engine variants; each must make the conformance
/// engine suite fail (`archon-conformance/tests/flaws.rs`).
#[doc(hidden)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub enum Flaw {
    #[default]
    None,
    /// Block hashes skip media content: same placeholder ids, other pixels
    /// share KV.
    PrefixIgnoresMedia,
    /// The sampler's random stream follows the batch slot instead of the
    /// request.
    RngBySlot,
    /// Preemption forgets the victim's KV blocks without releasing them.
    LeakOnPreempt,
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
