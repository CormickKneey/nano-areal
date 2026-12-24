use crate::attention::AttentionStore;
use crate::backend::Backend;
use crate::model::SeqChunk;
use crate::tensor::Tensor;
use crate::{Error, Result};

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AdapterSite {
    pub name: String,
    pub d_in: usize,
    pub d_out: usize,
}

impl AdapterSite {
    pub fn module(&self) -> &str {
        self.name.rsplit('.').next().unwrap_or(&self.name)
    }

    pub fn layer(&self) -> Option<usize> {
        let mut parts = self.name.split('.');
        while let Some(p) = parts.next() {
            if p == "layers" {
                return parts.next().and_then(|i| i.parse().ok());
            }
        }
        None
    }
}

pub trait Adapter<B: Backend>: Send + Sync {
    fn num_sites(&self) -> usize;

    fn delta(&self, site: usize, x: &Tensor<B>) -> Result<Option<Tensor<B>>>;
}

pub struct RowMasked<'a, B: Backend> {
    inner: &'a dyn Adapter<B>,
    rows: Vec<f32>,
    mask: std::sync::Mutex<Option<Tensor<B>>>,
}

impl<'a, B: Backend> RowMasked<'a, B> {
    pub fn new(inner: &'a dyn Adapter<B>, adapted: &[bool]) -> Self {
        let rows = adapted.iter().map(|&a| if a { 1.0 } else { 0.0 }).collect();
        Self { inner, rows, mask: std::sync::Mutex::new(None) }
    }

    fn mask_for(&self, d: &Tensor<B>) -> Result<Tensor<B>> {
        let mut shape = vec![1; d.rank()];
        match shape.first_mut() {
            Some(n) if d.shape()[0] == self.rows.len() => *n = self.rows.len(),
            _ => return Err(Error::shape(format!("delta {:?} for {} masked rows", d.shape(), self.rows.len()))),
        }
        let mut cached = self.mask.lock().unwrap_or_else(|p| p.into_inner());
        if let Some(m) = cached.as_ref().filter(|m| m.dtype() == d.dtype() && m.shape() == shape) {
            return Ok(m.clone());
        }
        let m = Tensor::from_f32(&self.rows, &shape)?.cast(d.dtype())?;
        *cached = Some(m.clone());
        Ok(m)
    }
}

impl<B: Backend> Adapter<B> for RowMasked<'_, B> {
    fn num_sites(&self) -> usize {
        self.inner.num_sites()
    }

    fn delta(&self, site: usize, x: &Tensor<B>) -> Result<Option<Tensor<B>>> {
        let Some(d) = self.inner.delta(site, x)? else { return Ok(None) };
        d.mul(&self.mask_for(&d)?).map(Some)
    }
}

pub fn check_adapter<B: Backend>(adapter: Option<&dyn Adapter<B>>, sites: usize) -> Result<()> {
    match adapter {
        Some(a) if a.num_sites() != sites => {
            Err(Error::invalid(format!("adapter built for {} sites, model has {sites}", a.num_sites())))
        }
        _ => Ok(()),
    }
}

#[derive(Clone, Debug)]
pub struct Embedded<B: Backend> {
    pub carry: Vec<Tensor<B>>,
    pub consts: Vec<Tensor<B>>,
}

pub trait Layered<B: Backend> {
    fn num_layers(&self) -> usize;

    fn embed(&self, chunks: &[SeqChunk<'_, B>]) -> Result<Embedded<B>>;

    fn layer(
        &self,
        i: usize,
        carry: &[Tensor<B>],
        consts: &[Tensor<B>],
        attn: &mut dyn AttentionStore<B>,
        adapter: Option<&dyn Adapter<B>>,
    ) -> Result<Vec<Tensor<B>>>;

    fn head(&self, carry: &[Tensor<B>], rows: &[usize]) -> Result<Tensor<B>>;
}
