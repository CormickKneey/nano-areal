//! LoRA adapters over a model's [`AdapterSite`]s, PEFT-compatible on disk.
//!
//! A site with factors `A (r, d_in)`, `B (d_out, r)` adds
//! `delta(x) = (x A^T) B^T * alpha / r`, computed in `x`'s dtype after
//! casting the factors (PEFT's `lora_B(lora_A(x)) * scaling`). Training
//! keeps f32 factors; a serving snapshot ([`Lora::cast`]) pre-casts them to
//! the compute dtype, which is bit-identical to the cast inside `delta`.

use std::collections::BTreeMap;
use std::path::Path;

use archon_core::{Adapter, AdapterSite, Backend, DType, Error, HostData, Result, Tensor};
use serde::{Deserialize, Serialize};

/// Hyper-parameters of a LoRA adapter.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct LoraConfig {
    pub rank: usize,
    pub alpha: f32,
    /// Module names (last path component, e.g. `q_proj`) to adapt.
    pub targets: Vec<String>,
}

impl Default for LoraConfig {
    fn default() -> Self {
        let targets = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"];
        Self { rank: 16, alpha: 32.0, targets: targets.map(String::from).to_vec() }
    }
}

impl LoraConfig {
    pub fn scale(&self) -> f32 {
        self.alpha / self.rank as f32
    }

    fn validate(&self) -> Result<()> {
        if self.rank == 0 || !self.alpha.is_finite() || self.targets.is_empty() {
            return Err(Error::config(format!("invalid LoRA config {self:?}")));
        }
        Ok(())
    }
}

/// Factors of one adapted site.
#[derive(Clone, Debug)]
pub struct LoraPair<B: Backend> {
    /// `(rank, d_in)`.
    pub a: Tensor<B>,
    /// `(d_out, rank)`.
    pub b: Tensor<B>,
}

/// A LoRA adapter for a model's site list (see the module docs).
#[derive(Clone, Debug)]
pub struct Lora<B: Backend> {
    config: LoraConfig,
    sites: Vec<AdapterSite>,
    pairs: Vec<Option<LoraPair<B>>>,
}

impl<B: Backend> Lora<B> {
    /// PEFT's default init: `A ~ U(-1/sqrt(d_in), 1/sqrt(d_in))` (kaiming
    /// uniform with `a = sqrt(5)`), `B = 0` — the adapter starts as a no-op.
    /// Deterministic in `seed`; f32 factors.
    pub fn init(config: LoraConfig, sites: &[AdapterSite], seed: u64) -> Result<Self> {
        Self::init_with(config, sites, seed, 0.0)
    }

    /// [`init`](Self::init) with `B ~ U(-b_bound, b_bound)` (tests: a
    /// non-trivial adapter).
    pub fn init_with(config: LoraConfig, sites: &[AdapterSite], seed: u64, b_bound: f64) -> Result<Self> {
        config.validate()?;
        let r = config.rank;
        let mut draw = 0u64;
        let mut uniform = |n: usize, bound: f64| -> Vec<f32> {
            (0..n)
                .map(|_| {
                    draw += 1;
                    ((archon_engine::sampling::uniform(seed, draw) * 2.0 - 1.0) * bound) as f32
                })
                .collect()
        };
        let pairs = sites
            .iter()
            .map(|s| {
                if !config.targets.iter().any(|t| t == s.module()) {
                    return Ok(None);
                }
                let a = uniform(r * s.d_in, 1.0 / (s.d_in as f64).sqrt());
                let b = uniform(s.d_out * r, b_bound);
                Ok(Some(LoraPair { a: Tensor::from_f32(&a, &[r, s.d_in])?, b: Tensor::from_f32(&b, &[s.d_out, r])? }))
            })
            .collect::<Result<_>>()?;
        Ok(Self { config, sites: sites.to_vec(), pairs })
    }

    /// An adapter from explicit factors (validated against `sites`).
    pub fn from_pairs(config: LoraConfig, sites: &[AdapterSite], pairs: Vec<Option<LoraPair<B>>>) -> Result<Self> {
        config.validate()?;
        if pairs.len() != sites.len() {
            return Err(Error::invalid(format!("{} LoRA pairs for {} sites", pairs.len(), sites.len())));
        }
        for (s, p) in sites.iter().zip(&pairs) {
            if let Some(p) = p
                && (p.a.shape() != [config.rank, s.d_in] || p.b.shape() != [s.d_out, config.rank])
            {
                return Err(Error::shape(format!(
                    "LoRA {} A {:?} B {:?} for rank {} ({} -> {})",
                    s.name,
                    p.a.shape(),
                    p.b.shape(),
                    config.rank,
                    s.d_in,
                    s.d_out
                )));
            }
        }
        Ok(Self { config, sites: sites.to_vec(), pairs })
    }

    pub fn config(&self) -> &LoraConfig {
        &self.config
    }

    pub fn sites(&self) -> &[AdapterSite] {
        &self.sites
    }

    pub fn pairs(&self) -> &[Option<LoraPair<B>>] {
        &self.pairs
    }

    /// Trainable tensors in a fixed order: `A`, `B` of each adapted site.
    pub fn tensors(&self) -> impl Iterator<Item = &Tensor<B>> {
        self.pairs.iter().flatten().flat_map(|p| [&p.a, &p.b])
    }

    /// Number of trainable values.
    pub fn num_params(&self) -> usize {
        self.tensors().map(Tensor::numel).sum()
    }

    /// The same adapter with every factor mapped (e.g. moved to another
    /// backend, cast, or re-wrapped as parameters).
    pub fn map<C: Backend>(&self, mut f: impl FnMut(&Tensor<B>) -> Result<Tensor<C>>) -> Result<Lora<C>> {
        let pairs = self
            .pairs
            .iter()
            .map(|p| p.as_ref().map(|p| Ok(LoraPair { a: f(&p.a)?, b: f(&p.b)? })).transpose())
            .collect::<Result<_>>()?;
        Ok(Lora { config: self.config.clone(), sites: self.sites.clone(), pairs })
    }

    /// Factors cast to `dtype` (a serving snapshot for activations of that dtype).
    pub fn cast(&self, dtype: DType) -> Result<Self> {
        self.map(|t| if t.dtype() == dtype { Ok(t.clone()) } else { t.cast(dtype) })
    }

    /// Write `adapter_config.json` + `adapter_model.safetensors` (PEFT
    /// layout, f32 factors) into `dir`.
    pub fn save_peft(&self, dir: &Path) -> Result<()> {
        std::fs::create_dir_all(dir)?;
        let modules: Vec<&str> = self.config.targets.iter().map(String::as_str).collect();
        let cfg = serde_json::json!({
            "peft_type": "LORA",
            "task_type": "CAUSAL_LM",
            "r": self.config.rank,
            "lora_alpha": self.config.alpha,
            "lora_dropout": 0.0,
            "bias": "none",
            "fan_in_fan_out": false,
            "use_rslora": false,
            "target_modules": target_regex(&self.sites, &modules),
        });
        std::fs::write(dir.join("adapter_config.json"), serde_json::to_vec_pretty(&cfg)?)?;
        let mut tensors = Vec::new();
        for (s, p) in self.sites.iter().zip(&self.pairs) {
            if let Some(p) = p {
                for (part, t) in [("lora_A", &p.a), ("lora_B", &p.b)] {
                    tensors.push((format!("base_model.model.{}.{part}.weight", s.name), t.shape(), t.to_vec_f32()?));
                }
            }
        }
        write_safetensors(&dir.join("adapter_model.safetensors"), &tensors)
    }

    /// Read a PEFT LoRA directory for `sites` (f32 factors). Sites without
    /// factors in the file are not adapted.
    pub fn load_peft(dir: &Path, sites: &[AdapterSite]) -> Result<Self> {
        let cfg: serde_json::Value = serde_json::from_slice(&std::fs::read(dir.join("adapter_config.json"))?)?;
        let rank = cfg["r"].as_u64().ok_or_else(|| Error::config("adapter_config.json: missing r"))? as usize;
        let alpha =
            cfg["lora_alpha"].as_f64().ok_or_else(|| Error::config("adapter_config.json: missing lora_alpha"))?;
        if cfg.get("use_rslora").and_then(|v| v.as_bool()) == Some(true) {
            return Err(Error::unsupported("rsLoRA scaling"));
        }
        let bytes = std::fs::read(dir.join("adapter_model.safetensors"))?;
        let st = safetensors::SafeTensors::deserialize(&bytes)
            .map_err(|e| Error::weights(format!("adapter_model.safetensors: {e}")))?;
        let load = |key: &str| -> Result<Option<Tensor<B>>> {
            let Ok(v) = st.tensor(key) else { return Ok(None) };
            let dt = DType::from_safetensors(&format!("{:?}", v.dtype()))?;
            let t = Tensor::<B>::from_host(HostData::Raw { dtype: dt, bytes: v.data() }, v.shape())?;
            Ok(Some(if dt == DType::F32 { t } else { t.cast(DType::F32)? }))
        };
        let mut targets = std::collections::BTreeSet::new();
        let mut pairs = Vec::with_capacity(sites.len());
        let mut used = 0;
        for s in sites {
            let key = |part: &str| format!("base_model.model.{}.{part}.weight", s.name);
            match (load(&key("lora_A"))?, load(&key("lora_B"))?) {
                (Some(a), Some(b)) => {
                    targets.insert(s.module().to_string());
                    used += 2;
                    pairs.push(Some(LoraPair { a, b }));
                }
                (None, None) => pairs.push(None),
                _ => return Err(Error::weights(format!("{}: lora_A without lora_B", s.name))),
            }
        }
        if used != st.len() {
            return Err(Error::weights(format!("adapter has {} tensors, {used} match the model's sites", st.len())));
        }
        let config = LoraConfig { rank, alpha: alpha as f32, targets: targets.into_iter().collect() };
        Self::from_pairs(config, sites, pairs)
    }
}

impl<B: Backend> Adapter<B> for Lora<B> {
    fn num_sites(&self) -> usize {
        self.sites.len()
    }

    fn delta(&self, site: usize, x: &Tensor<B>) -> Result<Option<Tensor<B>>> {
        let Some(Some(p)) = self.pairs.get(site) else { return Ok(None) };
        let dt = x.dtype();
        let cast = |t: &Tensor<B>| if t.dtype() == dt { Ok(t.clone()) } else { t.cast(dt) };
        let h = x.linear(&cast(&p.a)?, None)?;
        let y = h.linear(&cast(&p.b)?, None)?;
        y.mul_scalar(self.config.scale() as f64).map(Some)
    }
}

/// A PEFT `target_modules` regex (full match) naming exactly the adapted
/// sites' modules, so towers with same-named modules are not adapted.
fn target_regex(sites: &[AdapterSite], modules: &[&str]) -> String {
    let mut prefixes: Vec<String> = sites
        .iter()
        .filter(|s| modules.contains(&s.module()))
        .filter_map(|s| {
            let i = s.layer()?;
            let pre = s.name.split(&format!(".layers.{i}.")).next()?;
            Some(regex_escape(pre))
        })
        .collect();
    prefixes.sort();
    prefixes.dedup();
    let mut mods: BTreeMap<&str, ()> = BTreeMap::new();
    for m in modules {
        mods.insert(m, ());
    }
    let alts: Vec<&str> = mods.keys().copied().collect();
    format!(r"({})\.layers\.\d+\.\w+\.({})", prefixes.join("|"), alts.join("|"))
}

fn regex_escape(s: &str) -> String {
    s.chars().flat_map(|c| if c.is_ascii_alphanumeric() || c == '_' { vec![c] } else { vec!['\\', c] }).collect()
}

/// Minimal safetensors writer (f32 tensors, sorted keys).
fn write_safetensors(path: &Path, tensors: &[(String, Vec<usize>, Vec<f32>)]) -> Result<()> {
    let mut sorted: Vec<_> = tensors.iter().collect();
    sorted.sort_by(|a, b| a.0.cmp(&b.0));
    let mut header = serde_json::Map::new();
    let mut offset = 0usize;
    for (name, shape, data) in &sorted {
        let n = data.len() * 4;
        header.insert(
            name.clone(),
            serde_json::json!({ "dtype": "F32", "shape": shape, "data_offsets": [offset, offset + n] }),
        );
        offset += n;
    }
    let mut h = serde_json::to_vec(&serde_json::Value::Object(header))?;
    while h.len() % 8 != 0 {
        h.push(b' ');
    }
    let mut out = Vec::with_capacity(8 + h.len() + offset);
    out.extend_from_slice(&(h.len() as u64).to_le_bytes());
    out.extend_from_slice(&h);
    for (_, _, data) in &sorted {
        for v in data.iter() {
            out.extend_from_slice(&v.to_le_bytes());
        }
    }
    std::fs::write(path, out)?;
    Ok(())
}
