use std::fs::File;
use std::io::{BufRead, BufReader};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use std::time::{Instant, SystemTime};

use archon_core::{Backend, Error, Media, Model, Result};
use archon_engine::MediaItem;
use archon_models::Processor;
use archon_tokenizer::RenderOptions;
use archon_train::{AdamWConfig, Grad, Lora, LoraConfig, LossConfig, LossKind, Sample, TrainConfig, Trainer};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

use crate::SplitMix;

#[derive(Clone, Debug, Deserialize)]
pub struct SftRecord {
    pub messages: Vec<Value>,
    #[serde(default)]
    pub images: Vec<String>,
}

pub trait SftReplaySource: Send + Sync {
    fn sample(&self, n: usize, seed: u64) -> Result<Vec<Sample>>;
}

pub struct SftDataset {
    records: Vec<SftRecord>,
    base_dir: PathBuf,
    processor: Arc<Processor>,
    max_seq_len: Option<usize>,
}

impl SftDataset {
    pub fn load(
        jsonl_path: impl AsRef<Path>,
        dataset_dir: Option<PathBuf>,
        processor: Arc<Processor>,
        max_seq_len: Option<usize>,
    ) -> Result<Self> {
        let jsonl = jsonl_path.as_ref();
        let base_dir = dataset_dir.unwrap_or_else(|| jsonl.parent().map(Path::to_path_buf).unwrap_or_default());
        let file = File::open(jsonl)?;
        let reader = BufReader::new(file);
        let mut records = Vec::new();
        for (line_no, line) in reader.lines().enumerate() {
            let line = line?;
            let trimmed = line.trim();
            if trimmed.is_empty() {
                continue;
            }
            let rec: SftRecord = serde_json::from_str(trimmed)
                .map_err(|e| Error::invalid(format!("{}:{}: {e}", jsonl.display(), line_no + 1)))?;
            records.push(rec);
        }
        if records.is_empty() {
            return Err(Error::invalid(format!("{}: no SFT records", jsonl.display())));
        }
        Ok(Self { records, base_dir, processor, max_seq_len })
    }

    pub fn len(&self) -> usize {
        self.records.len()
    }

    pub fn is_empty(&self) -> bool {
        self.records.is_empty()
    }

    pub fn prepare(&self, idx: usize) -> Result<Option<Sample>> {
        let rec = self.records.get(idx).ok_or_else(|| Error::invalid(format!("no SFT record {idx}")))?;
        prepare_sft_sample(rec, &self.base_dir, &self.processor, self.max_seq_len)
    }
}

impl SftReplaySource for SftDataset {
    fn sample(&self, n: usize, seed: u64) -> Result<Vec<Sample>> {
        if n == 0 || self.records.is_empty() {
            return Ok(Vec::new());
        }
        let mut rng = SplitMix(seed ^ 0x5F7A_1234_ABCD_EF01);
        let mut out = Vec::with_capacity(n);
        let attempts = (n * 4).max(self.records.len());
        for _ in 0..attempts {
            if out.len() >= n {
                break;
            }
            let idx = (rng.next() as usize) % self.records.len();
            if let Some(s) = self.prepare(idx)? {
                out.push(s);
            }
        }
        Ok(out)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct FileStamp {
    modified: Option<SystemTime>,
    len: u64,
    inode: Option<u64>,
}

fn read_file_stamp(path: &Path) -> std::io::Result<FileStamp> {
    let meta = std::fs::metadata(path)?;
    #[cfg(unix)]
    let inode = {
        use std::os::unix::fs::MetadataExt;
        Some(meta.ino())
    };
    #[cfg(not(unix))]
    let inode = None;
    Ok(FileStamp { modified: meta.modified().ok(), len: meta.len(), inode })
}

struct ReloadState {
    dataset: Arc<SftDataset>,
    stamp: FileStamp,
    reloads: u64,
}

pub struct ReloadingSftDataset {
    jsonl_path: PathBuf,
    dataset_dir: Option<PathBuf>,
    processor: Arc<Processor>,
    max_seq_len: Option<usize>,
    state: Mutex<ReloadState>,
}

impl ReloadingSftDataset {
    pub fn open(
        jsonl_path: impl AsRef<Path>,
        dataset_dir: Option<PathBuf>,
        processor: Arc<Processor>,
        max_seq_len: Option<usize>,
    ) -> Result<Self> {
        let jsonl = jsonl_path.as_ref().to_path_buf();
        let stamp = read_file_stamp(&jsonl)?;
        let dataset = Arc::new(SftDataset::load(&jsonl, dataset_dir.clone(), processor.clone(), max_seq_len)?);
        Ok(Self {
            jsonl_path: jsonl,
            dataset_dir,
            processor,
            max_seq_len,
            state: Mutex::new(ReloadState { dataset, stamp, reloads: 0 }),
        })
    }

    pub fn reload_if_changed(&self) -> bool {
        let Ok(next_stamp) = read_file_stamp(&self.jsonl_path) else {
            return false;
        };
        {
            let guard = self.state.lock().unwrap_or_else(|p| p.into_inner());
            if guard.stamp == next_stamp {
                return false;
            }
        }
        match SftDataset::load(&self.jsonl_path, self.dataset_dir.clone(), self.processor.clone(), self.max_seq_len) {
            Ok(fresh) => {
                let fresh_len = fresh.len();
                let mut guard = self.state.lock().unwrap_or_else(|p| p.into_inner());
                guard.dataset = Arc::new(fresh);
                guard.stamp = next_stamp;
                guard.reloads += 1;
                eprintln!(
                    "reloaded sft replay {}: {} records (reload #{})",
                    self.jsonl_path.display(),
                    fresh_len,
                    guard.reloads
                );
                true
            }
            Err(err) => {
                eprintln!(
                    "warning: failed to reload sft replay {} (keeping cached dataset): {err}",
                    self.jsonl_path.display()
                );
                false
            }
        }
    }

    pub fn len(&self) -> usize {
        self.state.lock().unwrap_or_else(|p| p.into_inner()).dataset.len()
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    pub fn reload_count(&self) -> u64 {
        self.state.lock().unwrap_or_else(|p| p.into_inner()).reloads
    }
}

impl SftReplaySource for ReloadingSftDataset {
    fn sample(&self, n: usize, seed: u64) -> Result<Vec<Sample>> {
        self.reload_if_changed();
        let ds = Arc::clone(&self.state.lock().unwrap_or_else(|p| p.into_inner()).dataset);
        ds.sample(n, seed)
    }
}

fn load_image(raw: &str, base_dir: &Path) -> Result<Media> {
    let p = Path::new(raw);
    let path = if p.is_absolute() { p.to_path_buf() } else { base_dir.join(p) };
    let bytes = std::fs::read(&path).map_err(|e| Error::invalid(format!("reading image {}: {e}", path.display())))?;
    Ok(Media::Image(archon_media::decode_image(&bytes)?))
}

fn normalize_message(msg: &Value, inline_images: &mut Vec<String>) -> Result<Value> {
    let obj = msg.as_object().ok_or_else(|| Error::invalid("SFT message must be a JSON object"))?;
    let role = obj.get("role").and_then(Value::as_str).ok_or_else(|| Error::invalid("SFT message missing role"))?;
    let content = obj.get("content").cloned().unwrap_or(Value::String(String::new()));
    let normalized_content = match content {
        Value::String(s) => Value::String(s),
        Value::Array(blocks) => {
            let mut out = Vec::with_capacity(blocks.len());
            for block in blocks {
                let Some(b) = block.as_object() else { continue };
                match b.get("type").and_then(Value::as_str) {
                    Some("image") | Some("image_url") => {
                        if let Some(path) = b.get("image").and_then(Value::as_str) {
                            inline_images.push(path.to_string());
                        } else if let Some(url) =
                            b.get("image_url").and_then(|u| u.get("url").and_then(Value::as_str).or_else(|| u.as_str()))
                        {
                            inline_images.push(url.to_string());
                        }
                        out.push(json!({"type": "image"}));
                    }
                    Some("text") => {
                        let text = b.get("text").and_then(Value::as_str).unwrap_or_default();
                        out.push(json!({"type": "text", "text": text}));
                    }
                    _ => out.push(block),
                }
            }
            Value::Array(out)
        }
        other => other,
    };
    Ok(json!({"role": role, "content": normalized_content}))
}

pub fn prepare_sft_sample(
    rec: &SftRecord,
    base_dir: &Path,
    processor: &Processor,
    max_seq_len: Option<usize>,
) -> Result<Option<Sample>> {
    let Some(last_asst) = rec.messages.iter().rposition(|m| m.get("role").and_then(Value::as_str) == Some("assistant"))
    else {
        return Ok(None);
    };
    if last_asst == 0 {
        return Ok(None);
    }

    let mut inline_images = Vec::new();
    let mut prefix_msgs = Vec::with_capacity(last_asst);
    for msg in &rec.messages[..last_asst] {
        prefix_msgs.push(normalize_message(msg, &mut inline_images)?);
    }
    let mut asst_images = Vec::new();
    let asst_msg = normalize_message(&rec.messages[last_asst], &mut asst_images)?;

    let asst_text = match asst_msg.get("content") {
        Some(Value::String(s)) => s.clone(),
        Some(Value::Array(blocks)) => {
            blocks.iter().filter_map(|b| b.get("text").and_then(Value::as_str)).collect::<Vec<_>>().join("\n")
        }
        _ => String::new(),
    };
    if asst_text.trim().is_empty() {
        return Ok(None);
    }

    let image_paths: &[String] = if !rec.images.is_empty() { &rec.images } else { &inline_images };
    let media: Vec<Media> = image_paths.iter().map(|p| load_image(p, base_dir)).collect::<Result<_>>()?;
    let processed = processor.media().process_all(&media)?;

    let prefix_val = Value::Array(prefix_msgs.clone());
    let mut full_msgs = prefix_msgs;
    full_msgs.push(json!({"role": "assistant", "content": asst_text}));
    let full_val = Value::Array(full_msgs);

    let prefix_rendered =
        processor.chat().render(&prefix_val, &RenderOptions { add_generation_prompt: true, ..Default::default() })?;
    let full_rendered =
        processor.chat().render(&full_val, &RenderOptions { add_generation_prompt: false, ..Default::default() })?;

    let prompt = processor.chat().encode(&prefix_rendered, processed)?;
    let prompt_len = prompt.ids.len();
    if prompt_len == 0 {
        return Ok(None);
    }

    let completion_text = full_rendered.strip_prefix(&prefix_rendered).unwrap_or(&asst_text);
    let mut completion_ids = processor.chat().tokenizer().encode(completion_text)?;
    if completion_ids.is_empty() {
        return Ok(None);
    }

    if let Some(max_len) = max_seq_len {
        if prompt_len + 1 >= max_len {
            return Ok(None);
        }
        let budget = max_len - prompt_len;
        if completion_ids.len() > budget {
            completion_ids.truncate(budget);
        }
    }

    let mut tokens = prompt.ids;
    let completion_len = completion_ids.len();
    tokens.extend(completion_ids);
    let media_items = prompt.media.into_iter().map(|m| MediaItem::new(m.input)).collect();

    Ok(Some(Sample {
        tokens,
        media: media_items,
        prompt_len,
        mask: vec![1.0; completion_len],
        behavior: None,
        reward: 0.0,
        group: None,
        advantage: None,
    }))
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct SftConfig {
    pub epochs: usize,
    pub lr: f64,
    pub rank: usize,
    pub alpha: f32,
    pub max_seq_len: Option<usize>,
    pub grad_accum: usize,
    pub micro_batch_tokens: usize,
    pub seed: u64,
    pub init_adapter: Option<PathBuf>,
    pub out: PathBuf,
    pub log: bool,
}

impl Default for SftConfig {
    fn default() -> Self {
        Self {
            epochs: 2,
            lr: 5e-5,
            rank: 16,
            alpha: 32.0,
            max_seq_len: Some(2048),
            grad_accum: 4,
            micro_batch_tokens: 4096,
            seed: 0,
            init_adapter: None,
            out: PathBuf::from("runs/sft"),
            log: true,
        }
    }
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct SftEpochReport {
    pub epoch: usize,
    pub steps: usize,
    pub samples: usize,
    pub tokens: usize,
    pub mean_loss: f64,
    pub seconds: f64,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct SftSummary {
    pub epochs: Vec<SftEpochReport>,
    pub total_steps: usize,
    pub initial_loss: f64,
    pub final_loss: f64,
    pub adapter_dir: PathBuf,
    pub seconds: f64,
}

pub fn run_sft<B: Backend>(
    model: Arc<dyn Model<Grad<B>>>,
    dataset: &SftDataset,
    cfg: &SftConfig,
) -> Result<SftSummary> {
    if cfg.epochs == 0 || cfg.grad_accum == 0 {
        return Err(Error::config("epochs and grad_accum must be positive"));
    }
    let train_cfg = TrainConfig {
        loss: LossConfig { kind: LossKind::Sft, kl_coef: 0.0, ..LossConfig::default() },
        optim: AdamWConfig { lr: cfg.lr, ..AdamWConfig::default() },
        temperature: 1.0,
        micro_batch_tokens: cfg.micro_batch_tokens,
        ..TrainConfig::default()
    };
    let lora = match &cfg.init_adapter {
        Some(dir) => Lora::<B>::load_peft(dir, &model.adapter_sites())?,
        None => {
            let lcfg = LoraConfig { rank: cfg.rank, alpha: cfg.alpha, ..LoraConfig::default() };
            Lora::<B>::init(lcfg, &model.adapter_sites(), cfg.seed)?
        }
    };
    let mut trainer = Trainer::new(model, lora, train_cfg)?;
    std::fs::create_dir_all(&cfg.out)?;

    let t_start = Instant::now();
    let mut rng = SplitMix(cfg.seed ^ 0xA1B2_C3D4_E5F6_0718);
    let mut epoch_reports = Vec::with_capacity(cfg.epochs);
    let mut total_steps = 0usize;
    let mut initial_loss = None;
    let mut final_loss = 0.0;

    for epoch in 0..cfg.epochs {
        let t_ep = Instant::now();
        let mut order: Vec<usize> = (0..dataset.len()).collect();
        for i in (1..order.len()).rev() {
            let j = (rng.next() as usize) % (i + 1);
            order.swap(i, j);
        }

        let (mut ep_steps, mut ep_samples, mut ep_tokens, mut ep_skipped, mut ep_loss_sum) =
            (0usize, 0usize, 0usize, 0usize, 0.0f64);
        let mut batch: Vec<Sample> = Vec::with_capacity(cfg.grad_accum);

        let mut run_batch = |batch: &mut Vec<Sample>| -> Result<()> {
            let report = trainer.step(batch)?;
            if initial_loss.is_none() {
                initial_loss = Some(report.loss.loss);
            }
            final_loss = report.loss.loss;
            ep_loss_sum += report.loss.loss;
            ep_steps += 1;
            ep_samples += report.sequences;
            ep_tokens += report.scored;
            total_steps += 1;
            if cfg.log {
                let t = &report.timing;
                eprintln!(
                    "sft ep {}/{} step {}: loss {:.4} seqs {} tok {} scored {} mb {} | enc {:.1}s fwd {:.1}s head {:.1}s bwd {:.1}s opt {:.1}s tot {:.1}s",
                    epoch + 1,
                    cfg.epochs,
                    total_steps,
                    report.loss.loss,
                    report.sequences,
                    report.tokens,
                    report.scored,
                    report.micro_batches,
                    t.encode_s,
                    t.forward_s,
                    t.head_s,
                    t.backward_s,
                    t.optim_s,
                    t.total_s,
                );
            }
            batch.clear();
            Ok(())
        };

        for idx in order {
            let Some(sample) = dataset.prepare(idx)? else {
                ep_skipped += 1;
                continue;
            };
            batch.push(sample);
            if batch.len() >= cfg.grad_accum {
                run_batch(&mut batch)?;
            }
        }
        if !batch.is_empty() {
            run_batch(&mut batch)?;
        }
        if ep_steps == 0 {
            return Err(Error::invalid("SFT dataset produced 0 valid training samples"));
        }
        let mean_loss = ep_loss_sum / ep_steps as f64;
        let rep = SftEpochReport {
            epoch: epoch + 1,
            steps: ep_steps,
            samples: ep_samples,
            tokens: ep_tokens,
            mean_loss,
            seconds: t_ep.elapsed().as_secs_f64(),
        };
        if cfg.log {
            eprintln!(
                "sft epoch {}/{}: steps {} samples {} skipped {} tokens {} mean_loss {:.4} ({:.1}s)",
                rep.epoch, cfg.epochs, rep.steps, rep.samples, ep_skipped, rep.tokens, rep.mean_loss, rep.seconds
            );
        }
        epoch_reports.push(rep);
    }

    let adapter_dir = cfg.out.join("adapter");
    trainer.save(&adapter_dir)?;
    let summary = SftSummary {
        epochs: epoch_reports,
        total_steps,
        initial_loss: initial_loss.unwrap_or(0.0),
        final_loss,
        adapter_dir,
        seconds: t_start.elapsed().as_secs_f64(),
    };
    std::fs::write(cfg.out.join("sft_summary.json"), serde_json::to_vec_pretty(&summary)?)?;
    Ok(summary)
}
