use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Duration;

use archon_core::{DType, Model};
use archon_engine::{EngineConfig, EngineHandle};
use archon_models::{LoadOptions, ProcessorOptions};
use archon_reference::Reference;
use archon_rl::{
    AgentApi, EpisodeRecorder, RecorderConfig, ReloadingSftDataset, RunConfig, SftConfig, SftDataset, SftReplaySource,
    Truncation, read_resume_metrics, run_sft,
};
use archon_server::{AppState, InteractionSink, ServerConfig};
use archon_train::{AdamWConfig, Grad, Lora, LoraConfig, LossConfig, LossKind, Sample, TrainConfig, Trainer};
use serde_json::{Value, json};

fn fixture() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../fixtures/tiny-qwen3-vl")
}

fn write_test_png(path: &Path, w: u32, h: u32, rgb: [u8; 3]) {
    if let Some(p) = path.parent() {
        std::fs::create_dir_all(p).unwrap();
    }
    let file = std::fs::File::create(path).unwrap();
    let mut enc = png::Encoder::new(file, w, h);
    enc.set_color(png::ColorType::Rgb);
    enc.set_depth(png::BitDepth::Eight);
    let mut writer = enc.write_header().unwrap();
    let mut data = Vec::with_capacity((w * h * 3) as usize);
    for _ in 0..(w * h) {
        data.extend_from_slice(&rgb);
    }
    writer.write_image_data(&data).unwrap();
}

fn write_sft_jsonl(dir: &Path) -> PathBuf {
    let img_rel = "images/m1/t01_s0000.png";
    let img_abs = dir.join("images/m1/t01_s0001.png");
    write_test_png(&dir.join(img_rel), 40, 24, [120, 80, 200]);
    write_test_png(&img_abs, 40, 24, [60, 180, 90]);

    let rows = [
        json!({
            "images": [img_rel],
            "messages": [
                {"role": "system", "content": "Pick best action."},
                {"role": "user", "content": [{"type": "image", "image": img_rel}, {"type": "text", "text": "T1 Gold=3"}]},
                {"role": "assistant", "content": "<think>Buy unit.</think>\n<action>0</action>"}
            ]
        }),
        json!({
            "images": [img_abs.to_str().unwrap()],
            "messages": [
                {"role": "system", "content": "Pick best action."},
                {"role": "user", "content": [{"type": "image"}, {"type": "text", "text": "T2 Gold=4"}]},
                {"role": "assistant", "content": "<think>Upgrade tavern.</think>\n<action>1</action>"}
            ]
        }),
    ];
    let jsonl = dir.join("train_sft.jsonl");
    let body: String = rows.iter().map(|r| format!("{r}\n")).collect();
    std::fs::write(&jsonl, body).unwrap();
    jsonl
}

#[test]
fn sft_multimodal_reduces_loss_and_reloads_in_trainer() {
    let tmp = std::env::temp_dir().join(format!("archon-sft-test-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&tmp);
    let jsonl = write_sft_jsonl(&tmp);

    let processor = Arc::new(archon_models::load_processor(fixture(), &ProcessorOptions::default()).unwrap());
    let dataset = SftDataset::load(&jsonl, Some(tmp.clone()), processor, Some(512)).unwrap();
    assert_eq!(dataset.len(), 2);

    let model: Arc<dyn Model<Grad<Reference>>> =
        Arc::from(archon_models::load::<Grad<Reference>>(fixture(), &LoadOptions { dtype: DType::F32 }).unwrap());

    let out = tmp.join("run");
    let cfg = SftConfig {
        epochs: 4,
        lr: 2e-2,
        rank: 4,
        alpha: 8.0,
        max_seq_len: Some(512),
        grad_accum: 2,
        micro_batch_tokens: 1024,
        seed: 7,
        init_adapter: None,
        out: out.clone(),
        log: false,
    };
    let summary = run_sft::<Reference>(model.clone(), &dataset, &cfg).unwrap();
    assert_eq!(summary.epochs.len(), 4);
    assert!(
        summary.final_loss < summary.initial_loss,
        "SFT loss should decrease: {} -> {}",
        summary.initial_loss,
        summary.final_loss
    );
    assert!(summary.adapter_dir.join("adapter_model.safetensors").is_file());
    assert!(summary.adapter_dir.join("adapter_config.json").is_file());

    let loaded = Lora::<Reference>::load_peft(&summary.adapter_dir, &model.adapter_sites()).unwrap();
    let train_cfg = TrainConfig {
        loss: LossConfig { kind: LossKind::Grpo, kl_coef: 0.05, ..LossConfig::default() },
        optim: AdamWConfig { lr: 1e-3, ..AdamWConfig::default() },
        temperature: 1.0,
        ..TrainConfig::default()
    };
    let mut trainer = Trainer::new(model.clone(), loaded.clone(), train_cfg).unwrap();
    trainer.set_ref_adapter(Some(loaded)).unwrap();
    assert!(trainer.has_ref_adapter());

    let sample = dataset.prepare(0).unwrap().unwrap();
    let kl_init = trainer.mean_kl(&[sample]).unwrap();
    assert!(kl_init.abs() < 1e-5, "KL against own SFT init adapter must be ~0, got {kl_init}");

    let _ = std::fs::remove_dir_all(&tmp);
}

#[test]
fn kl_ref_init_anchors_to_sft_adapter_not_raw_base() {
    let model: Arc<dyn Model<Grad<Reference>>> =
        Arc::from(archon_models::load::<Grad<Reference>>(fixture(), &LoadOptions { dtype: DType::F32 }).unwrap());
    let lcfg = LoraConfig { rank: 4, alpha: 8.0, targets: vec!["q_proj".into(), "v_proj".into()] };
    let sft_lora = Lora::<Reference>::init_with(lcfg, &model.adapter_sites(), 11, 0.25).unwrap();
    let train_cfg = TrainConfig {
        loss: LossConfig { kind: LossKind::Grpo, kl_coef: 0.1, ..LossConfig::default() },
        optim: AdamWConfig { lr: 1e-3, ..AdamWConfig::default() },
        temperature: 1.0,
        ..TrainConfig::default()
    };

    let sample = Sample {
        tokens: vec![10, 20, 30, 40, 50, 60],
        media: vec![],
        prompt_len: 3,
        mask: vec![1.0, 1.0, 1.0],
        behavior: None,
        reward: 1.0,
        group: None,
        advantage: None,
    };

    let trainer_base_ref = Trainer::new(model.clone(), sft_lora.clone(), train_cfg.clone()).unwrap();
    let mut trainer_init_ref = Trainer::new(model, sft_lora.clone(), train_cfg).unwrap();
    trainer_init_ref.set_ref_adapter(Some(sft_lora)).unwrap();

    let kl_vs_base = trainer_base_ref.mean_kl(std::slice::from_ref(&sample)).unwrap();
    let kl_vs_init = trainer_init_ref.mean_kl(&[sample]).unwrap();
    assert!(kl_vs_init.abs() < 1e-6, "expected 0 KL vs init adapter, got {kl_vs_init}");
    assert!(kl_vs_base > 1e-4, "expected positive KL vs raw base weights, got {kl_vs_base}");
}

async fn spawn_agent_server(temp: f32) -> (EngineHandle, Arc<AgentApi>, String, Arc<archon_models::Processor>) {
    let cfg = EngineConfig { block_size: 4, num_blocks: Some(256), max_batched_tokens: 64, ..EngineConfig::default() };
    let engine = EngineHandle::spawn::<Grad<Reference>, _>(cfg, || {
        archon_models::load::<Grad<Reference>>(fixture(), &LoadOptions { dtype: DType::F32 })
            .map(|m| Arc::from(m) as Arc<dyn Model<Grad<Reference>>>)
    })
    .unwrap();
    let processor = Arc::new(archon_models::load_processor(fixture(), &ProcessorOptions::default()).unwrap());
    let recorder = Arc::new(EpisodeRecorder::with_config(RecorderConfig {
        untagged: true,
        temperature: Some(temp),
        capacity: Some(16),
    }));
    let api = AgentApi::new(engine.clone(), recorder.clone(), 4);
    let sink: Arc<dyn InteractionSink> = recorder;
    let state = AppState::with_sink(engine.clone(), processor.clone(), ServerConfig::default(), Some(sink)).unwrap();
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let base = format!("http://{}", listener.local_addr().unwrap());
    tokio::spawn(archon_server::serve_with(listener, state, api.router(), std::future::pending()));
    (engine, api, base, processor)
}

async fn chat_once(base: &str, text: &str, temp: f32) -> String {
    let body = json!({
        "messages": [{"role": "user", "content": text}],
        "max_tokens": 4, "temperature": temp, "seed": 3, "ignore_eos": true,
    });
    let r = reqwest::Client::new().post(format!("{base}/v1/chat/completions")).json(&body).send().await.unwrap();
    assert_eq!(r.status(), 200);
    r.json::<Value>().await.unwrap()["id"].as_str().unwrap().to_string()
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn mini_epochs_sft_replay_metadata_and_max_kl_rollback() {
    let tmp = std::env::temp_dir().join(format!("archon-rl-guards-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&tmp);
    let jsonl = write_sft_jsonl(&tmp);

    let temp = 0.8f32;
    let (engine, api, base, processor) = spawn_agent_server(temp).await;
    let sft_ds = Arc::new(SftDataset::load(&jsonl, Some(tmp.clone()), processor, Some(512)).unwrap());
    let out = tmp.join("rl_run");
    let run_cfg = RunConfig {
        steps: 1,
        groups_per_step: 1,
        max_offpolicyness: 1,
        max_inflight: 2,
        truncation: Truncation::Keep,
        mini_epochs: 2,
        sft_replay_ratio: 0.2,
        max_kl: Some(10.0),
        out: Some(out.clone()),
        record_media: false,
        ..RunConfig::default()
    };
    let mut hooks = api.hooks(None);
    hooks.sft_replay = Some(sft_ds);
    let init_ok = move |m: &Arc<dyn Model<Grad<Reference>>>| {
        let train = TrainConfig {
            loss: LossConfig { kind: LossKind::Grpo, kl_coef: 0.01, ..LossConfig::default() },
            optim: AdamWConfig { lr: 5e-3, ..AdamWConfig::default() },
            temperature: temp,
            ..TrainConfig::default()
        };
        let lcfg = LoraConfig { rank: 4, alpha: 8.0, targets: vec!["q_proj".into(), "v_proj".into()] };
        Trainer::new(m.clone(), Lora::<Reference>::init(lcfg, &m.adapter_sites(), 3)?, train)
    };
    let runner =
        tokio::spawn(archon_rl::run_with::<Reference, _>(engine.clone(), init_ok, api.clone(), None, run_cfg, hooks));

    let id1 = chat_once(&base, "turn one", temp).await;
    let id2 = chat_once(&base, "turn two", temp).await;
    let payload = json!({
        "task": "battlegrounds",
        "episodes": [
            {
                "id": id1, "reward": 1.0, "group": "bg:early",
                "state_changed": true, "action_valid": true,
                "episode_outcome": "top4", "decision_kind": "gameplay",
                "info": {"custom_metric": 2.0}
            },
            {
                "id": id2, "reward": -0.5, "group": "bg:early",
                "state_changed": false, "action_valid": true,
                "episode_outcome": "bottom4", "decision_kind": "gameplay",
                "info": {"custom_metric": 4.0}
            }
        ]
    });
    let r = reqwest::Client::new().post(format!("{base}/v1/rl/groups")).json(&payload).send().await.unwrap();
    assert_eq!(r.status(), 200);

    let summary = tokio::time::timeout(Duration::from_secs(120), runner).await.unwrap().unwrap().unwrap();
    assert_eq!(summary.steps.len(), 1);
    let step0 = &summary.steps[0];
    assert!(!step0.rolled_back);
    assert!(step0.post_kl.is_some());
    assert_eq!(step0.version, 2, "mini_epochs=2 advances policy version by 2");
    assert_eq!(engine.stats().policy_version, 2);
    assert!((step0.info["state_changed"] - 0.5).abs() < 1e-6);
    assert!((step0.info["action_valid"] - 1.0).abs() < 1e-6);
    assert!((step0.info["custom_metric"] - 3.0).abs() < 1e-6);

    let traj_text = std::fs::read_to_string(out.join("trajectories.jsonl")).unwrap();
    assert!(traj_text.contains("\"episode_outcome\":\"top4\""));
    assert!(traj_text.contains("\"decision_kind\":\"gameplay\""));

    let (engine2, api2, base2, _) = spawn_agent_server(temp).await;
    let run_cfg_rb = RunConfig {
        steps: 1,
        groups_per_step: 1,
        max_offpolicyness: 1,
        max_inflight: 2,
        truncation: Truncation::Keep,
        mini_epochs: 1,
        max_kl: Some(1e-9),
        ..RunConfig::default()
    };
    let hooks2 = api2.hooks(None);
    let init_rb = move |m: &Arc<dyn Model<Grad<Reference>>>| {
        let train = TrainConfig {
            loss: LossConfig { kind: LossKind::Grpo, kl_coef: 0.0, ..LossConfig::default() },
            optim: AdamWConfig { lr: 5e-2, ..AdamWConfig::default() },
            temperature: temp,
            ..TrainConfig::default()
        };
        let lcfg = LoraConfig { rank: 4, alpha: 8.0, targets: vec!["q_proj".into(), "v_proj".into()] };
        Trainer::new(m.clone(), Lora::<Reference>::init(lcfg, &m.adapter_sites(), 5)?, train)
    };
    let runner2 = tokio::spawn(archon_rl::run_with::<Reference, _>(
        engine2.clone(),
        init_rb,
        api2.clone(),
        None,
        run_cfg_rb,
        hooks2,
    ));

    let r1 = chat_once(&base2, "roll back a", temp).await;
    let r2 = chat_once(&base2, "roll back b", temp).await;
    let r = reqwest::Client::new()
        .post(format!("{base2}/v1/rl/groups"))
        .json(&json!({"episodes": [{"id": r1, "reward": 1.0}, {"id": r2, "reward": -1.0}]}))
        .send()
        .await
        .unwrap();
    assert_eq!(r.status(), 200);

    let summary2 = tokio::time::timeout(Duration::from_secs(120), runner2).await.unwrap().unwrap().unwrap();
    assert_eq!(summary2.steps.len(), 1);
    assert!(summary2.steps[0].rolled_back, "step should have rolled back: {:?}", summary2.steps[0]);
    assert!(summary2.steps[0].post_kl.unwrap() > 1e-9);
    assert_eq!(summary2.version, 0, "rolled-back step must restore version 0");
    assert_eq!(engine2.stats().policy_version, 0, "engine must not publish rolled-back adapter");

    let _ = std::fs::remove_dir_all(&tmp);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn resume_preserves_version_steps_optimizer_metrics_and_sft_kl_anchor() {
    let tmp = std::env::temp_dir().join(format!("archon-rl-resume-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&tmp);
    let sft_dir = tmp.join("sft_init");
    let out = tmp.join("rl_out");

    let model: Arc<dyn Model<Grad<Reference>>> =
        Arc::from(archon_models::load::<Grad<Reference>>(fixture(), &LoadOptions { dtype: DType::F32 }).unwrap());
    let lcfg = LoraConfig { rank: 4, alpha: 8.0, targets: vec!["q_proj".into(), "v_proj".into()] };
    let sft_init = Lora::<Reference>::init_with(lcfg, &model.adapter_sites(), 19, 0.2).unwrap();
    sft_init.save_peft(&sft_dir).unwrap();

    let temp = 0.8f32;
    let (engine1, api1, base1, _) = spawn_agent_server(temp).await;
    let run1_cfg = RunConfig {
        steps: 2,
        groups_per_step: 1,
        max_offpolicyness: 1,
        max_inflight: 2,
        truncation: Truncation::Keep,
        save_every: 1,
        max_kl: Some(10.0),
        post_kl_samples: 1,
        out: Some(out.clone()),
        record_media: false,
        ..RunConfig::default()
    };
    let sft_init_path = sft_dir.clone();
    let init1 = move |m: &Arc<dyn Model<Grad<Reference>>>| {
        let loaded = Lora::<Reference>::load_peft(&sft_init_path, &m.adapter_sites())?;
        let train = TrainConfig {
            loss: LossConfig { kind: LossKind::DrGrpo, kl_coef: 0.04, ..LossConfig::default() },
            optim: AdamWConfig { lr: 5e-3, ..AdamWConfig::default() },
            temperature: temp,
            ..TrainConfig::default()
        };
        let mut trainer = Trainer::new(m.clone(), loaded.clone(), train)?;
        trainer.set_ref_adapter(Some(loaded))?;
        Ok(trainer)
    };
    let r1 = tokio::spawn(archon_rl::run_with::<Reference, _>(
        engine1.clone(),
        init1,
        api1.clone(),
        None,
        run1_cfg,
        api1.hooks(None),
    ));
    for step_idx in 0..2 {
        let a = chat_once(&base1, &format!("prompt a {step_idx}"), temp).await;
        let b = chat_once(&base1, &format!("prompt b {step_idx}"), temp).await;
        let resp = reqwest::Client::new()
            .post(format!("{base1}/v1/rl/groups"))
            .json(&json!({"episodes": [{"id": a, "reward": 1.0}, {"id": b, "reward": -1.0}]}))
            .send()
            .await
            .unwrap();
        assert_eq!(resp.status(), 200);
    }
    let sum1 = tokio::time::timeout(Duration::from_secs(120), r1).await.unwrap().unwrap().unwrap();
    assert_eq!(sum1.version, 2);
    assert_eq!(sum1.steps.len(), 2);
    assert!(out.join("adapter").join("optimizer_state.safetensors").is_file());

    let (resumed_steps, resumed_last) = read_resume_metrics(&out).unwrap();
    assert_eq!(resumed_steps, 2);
    assert_eq!(resumed_last.as_ref().unwrap().version, 2);

    let probe_trainer = {
        let resumed_lora = Lora::<Reference>::load_peft(&out.join("adapter"), &model.adapter_sites()).unwrap();
        let anchor_lora = Lora::<Reference>::load_peft(&sft_dir, &model.adapter_sites()).unwrap();
        let train = TrainConfig {
            loss: LossConfig { kind: LossKind::DrGrpo, kl_coef: 0.04, ..LossConfig::default() },
            optim: AdamWConfig { lr: 5e-3, ..AdamWConfig::default() },
            temperature: temp,
            ..TrainConfig::default()
        };
        let mut t = Trainer::new(model.clone(), resumed_lora, train).unwrap();
        t.set_ref_adapter(Some(anchor_lora)).unwrap();
        t.restore_saved(&out.join("adapter")).unwrap();
        t
    };
    assert_eq!(probe_trainer.version(), 2);
    assert_eq!(probe_trainer.optimizer_steps(), 2);
    let kl_sample = Sample {
        tokens: vec![10, 20, 30, 40, 50, 60],
        media: vec![],
        prompt_len: 3,
        mask: vec![1.0, 1.0, 1.0],
        behavior: None,
        reward: 1.0,
        group: None,
        advantage: None,
    };
    let kl_vs_sft = probe_trainer.mean_kl(std::slice::from_ref(&kl_sample)).unwrap();
    assert!(kl_vs_sft > 1e-6, "resumed policy must have positive KL against anchored SFT init, got {kl_vs_sft}");

    let (engine2, api2, base2, _) = spawn_agent_server(temp).await;
    api2.seed_progress(resumed_steps, resumed_last);
    let run2_cfg = RunConfig {
        steps: 1,
        groups_per_step: 1,
        max_offpolicyness: 1,
        max_inflight: 2,
        truncation: Truncation::Keep,
        save_every: 1,
        max_kl: Some(10.0),
        post_kl_samples: 1,
        out: Some(out.clone()),
        record_media: false,
        start_step: resumed_steps,
        ..RunConfig::default()
    };
    let resume_dir = out.join("adapter");
    let sft_ref_path = sft_dir.clone();
    let init2 = move |m: &Arc<dyn Model<Grad<Reference>>>| {
        let resumed_lora = Lora::<Reference>::load_peft(&resume_dir, &m.adapter_sites())?;
        let anchor_lora = Lora::<Reference>::load_peft(&sft_ref_path, &m.adapter_sites())?;
        let train = TrainConfig {
            loss: LossConfig { kind: LossKind::DrGrpo, kl_coef: 0.04, ..LossConfig::default() },
            optim: AdamWConfig { lr: 5e-3, ..AdamWConfig::default() },
            temperature: temp,
            ..TrainConfig::default()
        };
        let mut trainer = Trainer::new(m.clone(), resumed_lora, train)?;
        trainer.set_ref_adapter(Some(anchor_lora))?;
        trainer.restore_saved(&resume_dir)?;
        Ok(trainer)
    };
    let r2 = tokio::spawn(archon_rl::run_with::<Reference, _>(
        engine2.clone(),
        init2,
        api2.clone(),
        None,
        run2_cfg,
        api2.hooks(None),
    ));

    for _ in 0..100 {
        if engine2.stats().policy_version == 2 {
            break;
        }
        tokio::time::sleep(Duration::from_millis(20)).await;
    }
    let st_before: Value =
        reqwest::Client::new().get(format!("{base2}/v1/rl/status")).send().await.unwrap().json().await.unwrap();
    assert_eq!(st_before["version"], 2);
    assert_eq!(st_before["steps"], 2);
    assert_eq!(st_before["last_step"]["version"], 2);

    let c = chat_once(&base2, "prompt c resumed", temp).await;
    let d = chat_once(&base2, "prompt d resumed", temp).await;
    let resp = reqwest::Client::new()
        .post(format!("{base2}/v1/rl/groups"))
        .json(&json!({"episodes": [{"id": c, "reward": 1.0}, {"id": d, "reward": -1.0}]}))
        .send()
        .await
        .unwrap();
    assert_eq!(resp.status(), 200);

    let sum2 = tokio::time::timeout(Duration::from_secs(120), r2).await.unwrap().unwrap().unwrap();
    assert_eq!(sum2.version, 3);
    assert_eq!(sum2.steps.len(), 1);
    assert_eq!(sum2.steps[0].step, 2);
    assert_eq!(sum2.steps[0].train.optim.step, 3);

    let metrics_lines: Vec<Value> = std::fs::read_to_string(out.join("metrics.jsonl"))
        .unwrap()
        .lines()
        .filter(|l| !l.trim().is_empty())
        .map(|l| serde_json::from_str(l).unwrap())
        .collect();
    assert_eq!(metrics_lines.len(), 3, "metrics.jsonl must be appended across resume");
    assert_eq!(metrics_lines[0]["step"], 0);
    assert_eq!(metrics_lines[1]["step"], 1);
    assert_eq!(metrics_lines[2]["step"], 2);
    assert_eq!(metrics_lines[2]["version"], 3);

    let traj_lines = std::fs::read_to_string(out.join("trajectories.jsonl")).unwrap().lines().count();
    assert_eq!(traj_lines, 6, "trajectories.jsonl must be appended across resume");

    let _ = std::fs::remove_dir_all(&tmp);
}

#[test]
fn tail_checkpointing_and_cached_ref_logprobs_match_full_recompute() {
    let model: Arc<dyn Model<Grad<Reference>>> =
        Arc::from(archon_models::load::<Grad<Reference>>(fixture(), &LoadOptions { dtype: DType::F32 }).unwrap());
    let lcfg = LoraConfig { rank: 4, alpha: 8.0, targets: vec!["q_proj".into(), "v_proj".into()] };
    let lora = Lora::<Reference>::init_with(lcfg, &model.adapter_sites(), 23, 0.1).unwrap();
    let samples = vec![
        Sample {
            tokens: vec![10, 20, 30, 40, 50, 60],
            media: vec![],
            prompt_len: 3,
            mask: vec![1.0, 1.0, 1.0],
            behavior: None,
            reward: 1.0,
            group: Some("g".into()),
            advantage: None,
        },
        Sample {
            tokens: vec![11, 21, 31, 41, 51, 61],
            media: vec![],
            prompt_len: 3,
            mask: vec![1.0, 1.0, 1.0],
            behavior: None,
            reward: 0.0,
            group: Some("g".into()),
            advantage: None,
        },
    ];
    let mk = |budget: usize| {
        let cfg = TrainConfig {
            loss: LossConfig { kind: LossKind::DrGrpo, kl_coef: 0.04, ..LossConfig::default() },
            optim: AdamWConfig { lr: 1e-2, ..AdamWConfig::default() },
            temperature: 0.7,
            checkpoint_budget_bytes: budget,
            ..TrainConfig::default()
        };
        let mut t = Trainer::new(model.clone(), lora.clone(), cfg).unwrap();
        t.set_ref_adapter(Some(lora.clone())).unwrap();
        t
    };
    let mut full_recompute = mk(0);
    let mut cached_tail = mk(1 << 30);
    let g0 = full_recompute.loss_and_grads(&samples).unwrap();
    let g1 = cached_tail.loss_and_grads(&samples).unwrap();
    assert_eq!(g0.loss.loss, g1.loss.loss);
    assert!(g1.ref_logprobs.is_some());
    for (a, b) in g0.grads.iter().zip(&g1.grads) {
        assert_eq!(a.to_vec_f32().unwrap(), b.to_vec_f32().unwrap());
    }
    let ref_lps = g1.ref_logprobs.clone();
    full_recompute.apply(g0).unwrap();
    cached_tail.apply(g1).unwrap();
    let kl_exact = full_recompute.mean_kl(&samples).unwrap();
    let kl_cached = cached_tail.mean_kl_with_ref(&samples, ref_lps.as_deref(), 0).unwrap();
    assert!((kl_exact - kl_cached).abs() < 1e-12, "{kl_exact} vs {kl_cached}");
    let kl_sub = cached_tail.mean_kl_with_ref(&samples, ref_lps.as_deref(), 1).unwrap();
    assert!(kl_sub.is_finite() && kl_sub >= 0.0);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn sft_replay_hot_reloads_between_rl_steps_and_tolerates_corrupt_write() {
    let tmp = std::env::temp_dir().join(format!("archon-sft-hot-reload-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&tmp);
    std::fs::create_dir_all(&tmp).unwrap();

    let row_a = json!({
        "images": [],
        "messages": [
            {"role": "system", "content": "Pick best action."},
            {"role": "user", "content": "T1 Gold=3"},
            {"role": "assistant", "content": "<think>Buy unit.</think>\n<action>0</action>"}
        ]
    });
    let row_b = json!({
        "images": [],
        "messages": [
            {"role": "system", "content": "Pick best action."},
            {"role": "user", "content": "T2 Gold=4"},
            {"role": "assistant", "content": "<think>Upgrade tavern to tier two now.</think>\n<action>1</action>"}
        ]
    });
    let row_c = json!({
        "images": [],
        "messages": [
            {"role": "system", "content": "Pick best action."},
            {"role": "user", "content": "T3 Gold=5"},
            {"role": "assistant", "content": "<think>Play minion from hand to board.</think>\n<action>2</action>"}
        ]
    });

    let jsonl = tmp.join("opd_replay.jsonl");
    std::fs::write(&jsonl, format!("{row_a}\n")).unwrap();

    let temp = 0.8f32;
    let (engine, api, base, processor) = spawn_agent_server(temp).await;
    let reloading = Arc::new(ReloadingSftDataset::open(&jsonl, Some(tmp.clone()), processor, Some(512)).unwrap());
    assert_eq!(reloading.len(), 1);
    assert_eq!(reloading.reload_count(), 0);

    let initial_samples = reloading.sample(4, 1).unwrap();
    assert_eq!(initial_samples.len(), 4);
    let initial_tokens = initial_samples[0].tokens.clone();

    let out = tmp.join("rl_run");
    let run_cfg = RunConfig {
        steps: 2,
        groups_per_step: 1,
        max_offpolicyness: 1,
        max_inflight: 2,
        truncation: Truncation::Keep,
        mini_epochs: 1,
        sft_replay_ratio: 0.2,
        out: Some(out),
        record_media: false,
        ..RunConfig::default()
    };
    let mut hooks = api.hooks(None);
    hooks.sft_replay = Some(reloading.clone() as Arc<dyn SftReplaySource>);
    let init = move |m: &Arc<dyn Model<Grad<Reference>>>| {
        let train = TrainConfig {
            loss: LossConfig { kind: LossKind::Grpo, kl_coef: 0.0, ..LossConfig::default() },
            optim: AdamWConfig { lr: 5e-3, ..AdamWConfig::default() },
            temperature: temp,
            ..TrainConfig::default()
        };
        let lcfg = LoraConfig { rank: 4, alpha: 8.0, targets: vec!["q_proj".into(), "v_proj".into()] };
        Trainer::new(m.clone(), Lora::<Reference>::init(lcfg, &m.adapter_sites(), 9)?, train)
    };
    let runner =
        tokio::spawn(archon_rl::run_with::<Reference, _>(engine.clone(), init, api.clone(), None, run_cfg, hooks));

    let a1 = chat_once(&base, "step one a", temp).await;
    let b1 = chat_once(&base, "step one b", temp).await;
    let r1 = reqwest::Client::new()
        .post(format!("{base}/v1/rl/groups"))
        .json(&json!({"episodes": [{"id": a1, "reward": 1.0}, {"id": b1, "reward": -1.0}]}))
        .send()
        .await
        .unwrap();
    assert_eq!(r1.status(), 200);

    for _ in 0..200 {
        let st: Value =
            reqwest::Client::new().get(format!("{base}/v1/rl/status")).send().await.unwrap().json().await.unwrap();
        if st["steps"] == 1 {
            break;
        }
        tokio::time::sleep(Duration::from_millis(25)).await;
    }
    assert_eq!(reloading.reload_count(), 0);
    assert_eq!(reloading.len(), 1);

    let tmp_jsonl = tmp.join(".opd_replay.jsonl.tmp");
    std::fs::write(&tmp_jsonl, format!("{row_a}\n{row_b}\n{row_c}\n")).unwrap();
    std::fs::rename(&tmp_jsonl, &jsonl).unwrap();

    let a2 = chat_once(&base, "step two a", temp).await;
    let b2 = chat_once(&base, "step two b", temp).await;
    let r2 = reqwest::Client::new()
        .post(format!("{base}/v1/rl/groups"))
        .json(&json!({"episodes": [{"id": a2, "reward": 1.0}, {"id": b2, "reward": -1.0}]}))
        .send()
        .await
        .unwrap();
    assert_eq!(r2.status(), 200);

    let summary = tokio::time::timeout(Duration::from_secs(120), runner).await.unwrap().unwrap().unwrap();
    assert_eq!(summary.steps.len(), 2);
    assert_eq!(reloading.reload_count(), 1);
    assert_eq!(reloading.len(), 3);

    let updated_samples = reloading.sample(16, 42).unwrap();
    assert!(updated_samples.iter().any(|s| s.tokens != initial_tokens));

    std::fs::write(&jsonl, "{not valid json\n").unwrap();
    let cached_samples = reloading.sample(2, 7).unwrap();
    assert_eq!(cached_samples.len(), 2);
    assert_eq!(reloading.len(), 3);
    assert_eq!(reloading.reload_count(), 1);

    let _ = std::fs::remove_dir_all(&tmp);
}
