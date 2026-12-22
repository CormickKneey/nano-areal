use archon_core::{Backend, Error, KvCache, Result, Tensor};

/// Contiguous per-sequence cache: each layer holds `(1, Hkv, len, D)` keys and
/// values, grown by concatenation. Simple and exact; the paged cache of the
/// engine replaces it for serving.
pub struct DenseKvCache<B: Backend> {
    len: usize,
    committed: Vec<Option<(Tensor<B>, Tensor<B>)>>,
    staged: Vec<Option<(Tensor<B>, Tensor<B>)>>,
}

impl<B: Backend> DenseKvCache<B> {
    pub fn new(num_layers: usize) -> Self {
        Self { len: 0, committed: vec![None; num_layers], staged: vec![None; num_layers] }
    }
}

impl<B: Backend> KvCache<B> for DenseKvCache<B> {
    fn len(&self) -> usize {
        self.len
    }

    fn append(&mut self, layer: usize, k: &Tensor<B>, v: &Tensor<B>) -> Result<(Tensor<B>, Tensor<B>)> {
        let slot = self.committed.get(layer).ok_or_else(|| Error::invalid(format!("kv layer {layer} out of range")))?;
        let (k, v) = match slot {
            None => (k.clone(), v.clone()),
            Some((ck, cv)) => (Tensor::concat(&[ck, k], 2)?, Tensor::concat(&[cv, v], 2)?),
        };
        self.staged[layer] = Some((k.clone(), v.clone()));
        Ok((k, v))
    }

    fn advance(&mut self, n: usize) -> Result<()> {
        let want = self.len + n;
        for (layer, staged) in self.staged.iter_mut().enumerate() {
            let (k, v) = staged.take().ok_or_else(|| Error::invalid(format!("kv layer {layer} was not staged")))?;
            if k.dim(2)? != want {
                return Err(Error::invalid(format!("kv layer {layer} has {} tokens, expected {want}", k.dim(2)?)));
            }
            self.committed[layer] = Some((k, v));
        }
        self.len = want;
        Ok(())
    }

    fn truncate(&mut self, len: usize) -> Result<()> {
        if len > self.len {
            return Err(Error::invalid(format!("truncate to {len} > {}", self.len)));
        }
        for slot in self.committed.iter_mut() {
            if let Some((k, v)) = slot.take() {
                *slot = (len > 0).then(|| Ok::<_, Error>((k.slice(2, 0, len)?, v.slice(2, 0, len)?))).transpose()?;
            }
        }
        self.staged.iter_mut().for_each(|s| *s = None);
        self.len = len;
        Ok(())
    }
}
