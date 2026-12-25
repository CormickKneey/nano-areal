use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Duration;

use archon_core::{DType, Model};
use archon_engine::{EngineConfig, EngineHandle};
use archon_models::{LoadOptions, ProcessorOptions};
use archon_reference::Reference;
use archon_rl::{AgentApi, EpisodeRecorder, RecorderConfig, RunConfig, SftConfig, SftDataset, Truncation, run_sft};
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
