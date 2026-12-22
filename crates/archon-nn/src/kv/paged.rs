use std::collections::HashMap;

use archon_core::attention::check_attend;
use archon_core::tensor::paged_attention;
use archon_core::{
    AttentionStore, Backend, DType, Error, KvStore, ModelSpec, PagedMeta, PagedSeq, Result, SeqId, Tensor,
};

use super::{Step, no_step, open_step, unknown};

/// Shape of a [`PagedStore`].
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct PagedConfig {
    pub num_layers: usize,
    pub num_blocks: usize,
    /// Tokens per block.
    pub block_size: usize,
    pub kv_heads: usize,
    pub head_dim: usize,
    pub dtype: DType,
}

impl PagedConfig {
    /// A pool of `num_blocks` blocks for `spec`'s attention layers.
    pub fn for_model(spec: &ModelSpec, block_size: usize, num_blocks: usize) -> Self {
        Self {
            num_layers: spec.num_layers,
            num_blocks,
            block_size,
            kv_heads: spec.num_kv_heads,
            head_dim: spec.head_dim,
            dtype: spec.dtype,
        }
    }

    /// Bytes of one token's keys and values across all layers.
    pub fn bytes_per_token(&self) -> usize {
        2 * self.num_layers * self.kv_heads * self.head_dim * self.dtype.size()
    }

    /// The largest pool within `bytes`.
    pub fn with_budget(mut self, bytes: usize) -> Self {
        self.num_blocks = bytes / (self.bytes_per_token() * self.block_size).max(1);
        self
    }
}

/// Reference-counted physical blocks with a LIFO free list.
#[derive(Clone, Debug)]
pub struct BlockAllocator {
    free: Vec<u32>,
    refs: Vec<u32>,
}

impl BlockAllocator {
    pub fn new(num_blocks: usize) -> Self {
        Self { free: (0..num_blocks as u32).rev().collect(), refs: vec![0; num_blocks] }
    }
    pub fn num_blocks(&self) -> usize {
        self.refs.len()
    }
    pub fn num_free(&self) -> usize {
        self.free.len()
    }
    /// References held on `block`.
    pub fn refs(&self, block: u32) -> u32 {
        self.refs.get(block as usize).copied().unwrap_or(0)
    }
    /// A free block with one reference.
    pub fn alloc(&mut self) -> Option<u32> {
        let b = self.free.pop()?;
        self.refs[b as usize] = 1;
        Some(b)
    }
    /// Another reference to an allocated block (prefix sharing).
    pub fn retain(&mut self, block: u32) -> Result<()> {
        match self.refs.get_mut(block as usize) {
            Some(r) if *r > 0 => {
                *r += 1;
                Ok(())
            }
            _ => Err(Error::invalid(format!("retain of free block {block}"))),
        }
    }
    /// Drop a reference; the last one frees the block.
    pub fn release(&mut self, block: u32) -> Result<()> {
        match self.refs.get_mut(block as usize) {
            Some(r) if *r > 0 => {
                *r -= 1;
                if *r == 0 {
                    self.free.push(block);
                }
                Ok(())
            }
            _ => Err(Error::invalid(format!("release of free block {block}"))),
        }
    }
    /// Reorder the free list (tests: block assignment must not matter).
    pub fn permute_free(&mut self, f: impl FnOnce(&mut [u32])) {
        f(&mut self.free);
    }
}

/// Paged KV: per-layer pools `(num_blocks * block_size, Hkv, D)` shared by
/// all sequences through block tables. A step reserves the blocks it needs
/// at [`begin`](KvStore::begin), writes each layer's rows with
/// [`Backend::scatter_rows`] and attends with [`Backend::paged_attention`];
/// rows written past a sequence's committed length are invisible until
/// commit, so abort only returns the step's fresh blocks.
pub struct PagedStore<B: Backend> {
    cfg: PagedConfig,
    pools: Vec<(Tensor<B>, Tensor<B>)>,
    alloc: BlockAllocator,
    seqs: HashMap<SeqId, Blocks>,
    next: u32,
    step: Option<PagedStep<B>>,
}

#[derive(Default)]
struct Blocks {
    blocks: Vec<u32>,
    len: usize,
}

struct PagedStep<B: Backend> {
    step: Step,
    meta: PagedMeta<B>,
    write_rows: Tensor<B>,
    /// Blocks appended to each batch entry at `begin`.
    grown: Vec<usize>,
}

impl<B: Backend> PagedStore<B> {
    pub fn new(cfg: PagedConfig) -> Result<Self> {
        if cfg.block_size == 0 || cfg.num_blocks == 0 || !cfg.dtype.is_float() {
            return Err(Error::config(format!("paged kv {cfg:?}")));
        }
        let shape = [cfg.num_blocks * cfg.block_size, cfg.kv_heads, cfg.head_dim];
        let pools = (0..cfg.num_layers)
            .map(|_| Ok((Tensor::zeros(&shape, cfg.dtype)?, Tensor::zeros(&shape, cfg.dtype)?)))
            .collect::<Result<_>>()?;
        Ok(Self { cfg, pools, alloc: BlockAllocator::new(cfg.num_blocks), seqs: HashMap::new(), next: 0, step: None })
    }

    pub fn config(&self) -> &PagedConfig {
        &self.cfg
    }
    pub fn allocator(&self) -> &BlockAllocator {
        &self.alloc
    }
    pub fn allocator_mut(&mut self) -> &mut BlockAllocator {
        &mut self.alloc
    }
    /// Block table of `seq` (may extend past its committed length).
    pub fn blocks(&self, seq: SeqId) -> Result<&[u32]> {
        Ok(&self.seqs.get(&seq).ok_or_else(|| unknown(seq))?.blocks)
    }
    /// Blocks `seq` needs to hold `len` tokens.
    fn blocks_for(&self, len: usize) -> usize {
        len.div_ceil(self.cfg.block_size)
    }
    fn release_tail(&mut self, seq: SeqId, keep: usize) -> Result<()> {
        let s = self.seqs.get_mut(&seq).ok_or_else(|| unknown(seq))?;
        for b in s.blocks.drain(keep.min(s.blocks.len())..) {
            self.alloc.release(b)?;
        }
        Ok(())
    }
}

impl<B: Backend> AttentionStore<B> for PagedStore<B> {
    fn query_lens(&self) -> &[usize] {
        self.step.as_ref().map_or(&[], |s| &s.step.lens)
    }

    fn attend(&mut self, layer: usize, q: &Tensor<B>, k: &Tensor<B>, v: &Tensor<B>, scale: f32) -> Result<Tensor<B>> {
        let step = self.step.as_mut().ok_or_else(no_step)?;
        let (_, _, hkv, d) = check_attend(q, k, v, &step.step.lens)?;
        if (hkv, d, k.dtype()) != (self.cfg.kv_heads, self.cfg.head_dim, self.cfg.dtype) {
            return Err(Error::shape(format!("attend k {:?}/{} into {:?}", k.shape(), k.dtype(), self.cfg)));
        }
        step.step.mark(layer)?;
        let (kp, vp) = &mut self.pools[layer];
        *kp = kp.scatter_rows(&step.write_rows, k)?;
        *vp = vp.scatter_rows(&step.write_rows, v)?;
        paged_attention(q, kp, vp, &step.meta, scale)
    }
}

impl<B: Backend> KvStore<B> for PagedStore<B> {
    fn num_layers(&self) -> usize {
        self.cfg.num_layers
    }

    fn add_seq(&mut self) -> SeqId {
        let id = SeqId(self.next);
        self.next += 1;
        self.seqs.insert(id, Blocks::default());
        id
    }

    fn remove_seq(&mut self, seq: SeqId) -> Result<()> {
        if self.step.is_some() {
            return Err(open_step());
        }
        self.release_tail(seq, 0)?;
        self.seqs.remove(&seq);
        Ok(())
    }

    fn seq_len(&self, seq: SeqId) -> Result<usize> {
        Ok(self.seqs.get(&seq).ok_or_else(|| unknown(seq))?.len)
    }

    fn truncate(&mut self, seq: SeqId, len: usize) -> Result<()> {
        if self.step.is_some() {
            return Err(open_step());
        }
        let have = self.seq_len(seq)?;
        if len > have {
            return Err(Error::invalid(format!("truncate {seq:?} to {len} > {have}")));
        }
        self.release_tail(seq, self.blocks_for(len))?;
        self.seqs.get_mut(&seq).expect("checked").len = len;
        Ok(())
    }

    fn begin(&mut self, batch: &[(SeqId, usize)]) -> Result<()> {
        if self.step.is_some() {
            return Err(open_step());
        }
        let step = Step::new(batch, self.cfg.num_layers, |s| self.seqs.contains_key(&s))?;
        let grown: Vec<usize> = batch
            .iter()
            .map(|&(seq, n)| {
                let s = &self.seqs[&seq];
                self.blocks_for(s.len + n).saturating_sub(s.blocks.len())
            })
            .collect();
        let need: usize = grown.iter().sum();
        if need > self.alloc.num_free() {
            return Err(Error::capacity(format!("kv step needs {need} blocks, {} free", self.alloc.num_free())));
        }
        for (&(seq, _), &g) in batch.iter().zip(&grown) {
            let s = self.seqs.get_mut(&seq).expect("validated");
            s.blocks.extend((0..g).map(|_| self.alloc.alloc().expect("counted")));
        }
        let seqs = batch
            .iter()
            .map(|&(seq, n)| {
                let s = &self.seqs[&seq];
                PagedSeq { q_len: n, kv_len: s.len + n, blocks: s.blocks.clone() }
            })
            .collect();
        let meta = PagedMeta::<B>::new(self.cfg.block_size, self.cfg.num_blocks, seqs).map(|meta| {
            let rows = Tensor::from_inner(meta.write_rows().clone());
            (meta, rows)
        });
        match meta {
            Ok((meta, write_rows)) => {
                self.step = Some(PagedStep { step, meta, write_rows, grown });
                Ok(())
            }
            Err(e) => {
                self.unwind(batch, &grown)?;
                Err(e)
            }
        }
    }

    fn commit(&mut self) -> Result<()> {
        let step = self.step.as_ref().ok_or_else(no_step)?;
        step.step.complete()?;
        let step = self.step.take().expect("checked");
        for &(seq, n) in &step.step.batch {
            self.seqs.get_mut(&seq).expect("validated").len += n;
        }
        Ok(())
    }

    fn abort(&mut self) {
        if let Some(step) = self.step.take() {
            self.unwind(&step.step.batch, &step.grown).expect("blocks of an open step are allocated");
        }
    }
}

impl<B: Backend> PagedStore<B> {
    /// Return the blocks `begin` appended.
    fn unwind(&mut self, batch: &[(SeqId, usize)], grown: &[usize]) -> Result<()> {
        for (&(seq, _), &g) in batch.iter().zip(grown) {
            let keep = self.seqs[&seq].blocks.len() - g;
            self.release_tail(seq, keep)?;
        }
        Ok(())
    }
}
