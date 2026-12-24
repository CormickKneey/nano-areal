use std::collections::{BTreeMap, HashMap};

use archon_core::attention::check_attend;
use archon_core::tensor::paged_attention;
use archon_core::{
    AttentionStore, Backend, DType, Error, KvStore, ModelSpec, PagedMeta, PagedSeq, Result, SeqId, Tensor,
};

use super::{Step, no_step, open_step, unknown};

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct PagedConfig {
    pub num_layers: usize,
    pub num_blocks: usize,
    pub block_size: usize,
    pub kv_heads: usize,
    pub head_dim: usize,
    pub dtype: DType,
}

impl PagedConfig {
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

    pub fn bytes_per_token(&self) -> usize {
        2 * self.num_layers * self.kv_heads * self.head_dim * self.dtype.size()
    }

    pub fn with_budget(mut self, bytes: usize) -> Self {
        self.num_blocks = bytes / (self.bytes_per_token() * self.block_size).max(1);
        self
    }
}

#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct BlockHash(pub [u8; 32]);

#[derive(Clone, Debug)]
pub struct BlockAllocator {
    free: Vec<u32>,
    refs: Vec<u32>,
    hash: Vec<Option<BlockHash>>,
    cached: HashMap<BlockHash, u32>,
    evictable: BTreeMap<u64, u32>,
    stamp: Vec<u64>,
    clock: u64,
}

impl BlockAllocator {
    pub fn new(num_blocks: usize) -> Self {
        Self {
            free: (0..num_blocks as u32).rev().collect(),
            refs: vec![0; num_blocks],
            hash: vec![None; num_blocks],
            cached: HashMap::new(),
            evictable: BTreeMap::new(),
            stamp: vec![0; num_blocks],
            clock: 0,
        }
    }
    pub fn num_blocks(&self) -> usize {
        self.refs.len()
    }
    pub fn num_free(&self) -> usize {
        self.free.len()
    }
    pub fn num_evictable(&self) -> usize {
        self.evictable.len()
    }
    pub fn num_available(&self) -> usize {
        self.free.len() + self.evictable.len()
    }
    pub fn num_cached(&self) -> usize {
        self.cached.len()
    }
    pub fn refs(&self, block: u32) -> u32 {
        self.refs.get(block as usize).copied().unwrap_or(0)
    }
    pub fn hash(&self, block: u32) -> Option<BlockHash> {
        self.hash.get(block as usize).copied().flatten()
    }
    pub fn lookup(&self, hash: &BlockHash) -> Option<u32> {
        self.cached.get(hash).copied()
    }
    pub fn alloc(&mut self) -> Option<u32> {
        let b = match self.free.pop() {
            Some(b) => b,
            None => {
                let (_, b) = self.evictable.pop_first()?;
                let h = self.hash[b as usize].take().expect("evictable blocks are cached");
                self.cached.remove(&h);
                b
            }
        };
        self.refs[b as usize] = 1;
        Some(b)
    }
    pub fn retain(&mut self, block: u32) -> Result<()> {
        let i = block as usize;
        match self.refs.get(i) {
            Some(&r) if r > 0 => self.refs[i] += 1,
            Some(_) if self.evictable.remove(&self.stamp[i]).is_some() => self.refs[i] = 1,
            _ => return Err(Error::invalid(format!("retain of free block {block}"))),
        }
        Ok(())
    }
    pub fn release(&mut self, block: u32) -> Result<()> {
        let i = block as usize;
        match self.refs.get_mut(i) {
            Some(r) if *r > 0 => {
                *r -= 1;
                if *r == 0 {
                    if self.hash[i].is_some() {
                        self.clock += 1;
                        self.stamp[i] = self.clock;
                        self.evictable.insert(self.clock, block);
                    } else {
                        self.free.push(block);
                    }
                }
                Ok(())
            }
            _ => Err(Error::invalid(format!("release of free block {block}"))),
        }
    }
    pub fn register(&mut self, block: u32, hash: BlockHash) -> Result<bool> {
        let i = block as usize;
        if self.refs(block) == 0 || self.hash[i].is_some() {
            return Err(Error::invalid(format!("register of free or cached block {block}")));
        }
        if self.cached.contains_key(&hash) {
            return Ok(false);
        }
        self.cached.insert(hash, block);
        self.hash[i] = Some(hash);
        Ok(true)
    }
    pub fn unregister(&mut self, block: u32) -> Result<()> {
        if self.refs(block) == 0 {
            return Err(Error::invalid(format!("unregister of unreferenced block {block}")));
        }
        if let Some(h) = self.hash[block as usize].take() {
            self.cached.remove(&h);
        }
        Ok(())
    }
    pub fn reset_cache(&mut self) {
        self.cached.clear();
        self.hash.iter_mut().for_each(|h| *h = None);
        let evicted = std::mem::take(&mut self.evictable);
        self.free.extend(evicted.into_values().rev());
    }
    pub fn permute_free(&mut self, f: impl FnOnce(&mut [u32])) {
        f(&mut self.free);
    }
}

#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub struct PrefixHit {
    pub blocks: usize,
    pub evictable: usize,
}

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
    hashed: usize,
}

struct PagedStep<B: Backend> {
    step: Step,
    meta: PagedMeta<B>,
    write_rows: Tensor<B>,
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
    pub fn blocks(&self, seq: SeqId) -> Result<&[u32]> {
        Ok(&self.seqs.get(&seq).ok_or_else(|| unknown(seq))?.blocks)
    }
    pub fn block_size(&self) -> usize {
        self.cfg.block_size
    }
    pub fn num_available(&self) -> usize {
        self.alloc.num_available()
    }
    fn blocks_for(&self, len: usize) -> usize {
        len.div_ceil(self.cfg.block_size)
    }
    pub fn blocks_to_grow(&self, seq: SeqId, n: usize) -> Result<usize> {
        let s = self.seqs.get(&seq).ok_or_else(|| unknown(seq))?;
        Ok(self.blocks_for(s.len + n).saturating_sub(s.blocks.len()))
    }
    pub fn pools(&self) -> impl Iterator<Item = &Tensor<B>> {
        self.pools.iter().flat_map(|(k, v)| [k, v])
    }

    pub fn prefix_hit(&self, hashes: &[BlockHash]) -> PrefixHit {
        let mut hit = PrefixHit::default();
        for h in hashes {
            let Some(b) = self.alloc.lookup(h) else { break };
            hit.blocks += 1;
            hit.evictable += usize::from(self.alloc.refs(b) == 0);
        }
        hit
    }

    pub fn add_seq_cached(&mut self, hashes: &[BlockHash]) -> Result<(SeqId, usize)> {
        if self.step.is_some() {
            return Err(open_step());
        }
        let mut blocks = Vec::new();
        for h in hashes {
            let Some(b) = self.alloc.lookup(h) else { break };
            self.alloc.retain(b)?;
            blocks.push(b);
        }
        let id = self.add_seq();
        let len = blocks.len() * self.cfg.block_size;
        let hashed = blocks.len();
        self.seqs.insert(id, Blocks { blocks, len, hashed });
        Ok((id, len))
    }

    pub fn cache_blocks(&mut self, seq: SeqId, hashes: &[BlockHash]) -> Result<usize> {
        if self.step.is_some() {
            return Err(open_step());
        }
        let bs = self.cfg.block_size;
        let s = self.seqs.get_mut(&seq).ok_or_else(|| unknown(seq))?;
        let full = hashes.len().min(s.len / bs);
        let mut added = 0;
        for (&b, &h) in s.blocks[..full].iter().zip(hashes).skip(s.hashed) {
            added += usize::from(self.alloc.register(b, h)?);
        }
        s.hashed = s.hashed.max(full);
        Ok(added)
    }

    pub fn reset_prefix_cache(&mut self) {
        self.alloc.reset_cache();
        self.seqs.values_mut().for_each(|s| s.hashed = 0);
    }

    fn release_tail(&mut self, seq: SeqId, keep: usize) -> Result<()> {
        let s = self.seqs.get_mut(&seq).ok_or_else(|| unknown(seq))?;
        for b in s.blocks.drain(keep.min(s.blocks.len())..).rev() {
            self.alloc.release(b)?;
        }
        Ok(())
    }

    fn own_block(&mut self, seq: SeqId, i: usize) -> Result<()> {
        let src = self.seqs[&seq].blocks[i];
        if self.alloc.refs(src) == 1 {
            return self.alloc.unregister(src);
        }
        let dst = self.alloc.alloc().ok_or_else(|| Error::capacity("no block for copy-on-write"))?;
        let (bs, slots) = (self.cfg.block_size, self.cfg.num_blocks * self.cfg.block_size);
        let rows = |b: u32| {
            Tensor::<B>::from_i32(&(0..bs as i32).map(|r| b as i32 * bs as i32 + r).collect::<Vec<_>>(), &[bs])
        };
        let copy = (|| {
            let (from, to) = (rows(src)?, rows(dst)?);
            let row = [bs, self.cfg.kv_heads, self.cfg.head_dim];
            let flat = [slots, self.cfg.kv_heads * self.cfg.head_dim];
            self.pools
                .iter()
                .map(|(k, v)| {
                    let mv = |p: &Tensor<B>| p.scatter_rows(&to, &p.reshape(&flat)?.gather(&from)?.reshape(&row)?);
                    Ok((mv(k)?, mv(v)?))
                })
                .collect::<Result<Vec<_>>>()
        })();
        match copy {
            Ok(pools) => {
                self.pools = pools;
                self.seqs.get_mut(&seq).expect("checked").blocks[i] = dst;
                self.alloc.release(src)
            }
            Err(e) => {
                self.alloc.release(dst)?;
                Err(e)
            }
        }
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
        let bs = self.cfg.block_size;
        if !len.is_multiple_of(bs) {
            self.own_block(seq, len / bs)?;
        }
        self.release_tail(seq, self.blocks_for(len))?;
        let s = self.seqs.get_mut(&seq).expect("checked");
        s.len = len;
        s.hashed = s.hashed.min(len / bs);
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
        if need > self.alloc.num_available() {
            return Err(Error::capacity(format!(
                "kv step needs {need} blocks, {} available",
                self.alloc.num_available()
            )));
        }
        for &(seq, _) in batch {
            let s = &self.seqs[&seq];
            if let Some(&b) = s.blocks.get(s.len / self.cfg.block_size)
                && (self.alloc.refs(b) != 1 || self.alloc.hash(b).is_some())
            {
                return Err(Error::invalid(format!("{seq:?} would write shared or cached block {b}")));
            }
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
    fn unwind(&mut self, batch: &[(SeqId, usize)], grown: &[usize]) -> Result<()> {
        for (&(seq, _), &g) in batch.iter().zip(grown) {
            let keep = self.seqs[&seq].blocks.len() - g;
            self.release_tail(seq, keep)?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn h(i: u8) -> BlockHash {
        BlockHash([i; 32])
    }

    #[test]
    fn cached_blocks_are_evicted_least_recently_released_first() {
        let mut a = BlockAllocator::new(4);
        let blocks: Vec<u32> = (0..4).map(|_| a.alloc().unwrap()).collect();
        for (i, &b) in blocks.iter().enumerate().take(3) {
            assert!(a.register(b, h(i as u8)).unwrap());
        }
        assert!(!a.register(blocks[3], h(0)).unwrap(), "a duplicate key keeps the first block");
        for &b in blocks.iter().rev() {
            a.release(b).unwrap();
        }
        assert_eq!((a.num_free(), a.num_evictable(), a.num_available()), (1, 3, 4));
        a.retain(blocks[0]).unwrap();
        assert_eq!((a.refs(blocks[0]), a.num_evictable()), (1, 2));
        assert_eq!(a.alloc(), Some(blocks[3]));
        assert_eq!(a.alloc(), Some(blocks[2]));
        assert_eq!(a.lookup(&h(2)), None);
        assert_eq!(a.lookup(&h(1)), Some(blocks[1]));
        assert_eq!(a.alloc(), Some(blocks[1]));
        assert_eq!(a.alloc(), None);
        assert!(a.retain(blocks[1]).is_ok() && a.retain(99).is_err());
    }

    #[test]
    fn reset_frees_evictable_blocks() {
        let mut a = BlockAllocator::new(2);
        let (x, y) = (a.alloc().unwrap(), a.alloc().unwrap());
        a.register(x, h(1)).unwrap();
        a.register(y, h(2)).unwrap();
        a.release(x).unwrap();
        a.reset_cache();
        assert_eq!((a.num_free(), a.num_evictable(), a.num_cached(), a.hash(y)), (1, 0, 0, None));
        a.release(y).unwrap();
        assert_eq!(a.num_free(), 2);
    }
}
