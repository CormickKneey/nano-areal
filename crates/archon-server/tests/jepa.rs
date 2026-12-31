mod common;

use archon_jepa::{JepaApi, JepaConfig, JepaWorldModel, LossWeights};
use archon_reference::Reference;
use archon_server::ServerConfig;
use archon_train::AdamWConfig;
use common::Launch;
use serde_json::{Value, json};

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn jepa_http_routes_score_value_train_and_auth() {
    let cfg = JepaConfig::tiny();
    let model = JepaWorldModel::<Reference>::new(cfg.clone(), 41).expect("init model");
    let api =
        JepaApi::new(model, AdamWConfig { lr: 3e-3, ..AdamWConfig::default() }, LossWeights::default()).expect("api");
    let s = Launch {
        config: ServerConfig { model_name: "tiny".into(), api_key: Some("jepa-key".into()), ..ServerConfig::default() },
        extra: api.router(),
        ..Launch::default()
    }
    .start()
    .await;

    let unauth = s.http.get(format!("{}/v1/jepa/status", s.url)).send().await.unwrap();
    assert_eq!(unauth.status().as_u16(), 401);

    let status_resp = s.http.get(format!("{}/v1/jepa/status", s.url)).bearer_auth("jepa-key").send().await.unwrap();
    assert_eq!(status_resp.status().as_u16(), 200);
    let st: Value = status_resp.json().await.unwrap();
    assert_eq!(st["steps"], 0);

    let vision = vec![0.25f32; cfg.vision_dim];
    let hud = vec![0.1f32; cfg.hud_dim];
    let enc_resp = s
        .http
        .post(format!("{}/v1/jepa/encode", s.url))
        .bearer_auth("jepa-key")
        .json(&json!({
            "vision_features": vision,
            "hud_features": hud,
            "return_vision_features": false
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(enc_resp.status().as_u16(), 200);
    let enc: Value = enc_resp.json().await.unwrap();
    let latent = enc["latent"].as_array().expect("latent array");
    assert_eq!(latent.len(), cfg.latent_dim);

    let val_resp = s
        .http
        .post(format!("{}/v1/jepa/value", s.url))
        .bearer_auth("jepa-key")
        .json(&json!({ "latent": latent }))
        .send()
        .await
        .unwrap();
    assert_eq!(val_resp.status().as_u16(), 200);
    let val: Value = val_resp.json().await.unwrap();
    let ep = val["expected_placement"].as_f64().unwrap();
    let cw = val["combat_win_prob"].as_f64().unwrap();
    let sv = val["scalar_value"].as_f64().unwrap();
    assert!((1.0..=8.0).contains(&ep), "expected_placement={ep}");
    assert!((0.0..=1.0).contains(&cw), "combat_win_prob={cw}");
    assert!((-1.0..=1.0).contains(&sv), "scalar_value={sv}");
    assert!(val["expected_hp_delta"].as_f64().unwrap().is_finite());

    let goal_embed = vec![0.05f32; 128];
    let cands = json!([
        {"op": "UPGRADE", "slot_index": -1, "x1": 0.398, "y1": 0.18, "x2": 0.398, "y2": 0.18, "is_drag": false, "label": "UPGRADE"},
        {"op": "BUY", "slot_index": 0, "x1": 0.35, "y1": 0.36, "x2": 0.5, "y2": 0.9, "is_drag": true, "label": "BUY(0)"},
        {"op": "END_TURN", "slot_index": -1, "x1": 0.84, "y1": 0.46, "x2": 0.84, "y2": 0.46, "is_drag": false, "label": "END_TURN"}
    ]);
    let score_resp = s
        .http
        .post(format!("{}/v1/jepa/score", s.url))
        .bearer_auth("jepa-key")
        .json(&json!({
            "latent": latent,
            "candidates": cands,
            "goal_embed": goal_embed,
            "causal_weight": 0.6,
            "value_weight": 0.8,
            "policy_weight": 0.5,
            "entropy_threshold": 0.0001,
            "causal_prob_floor": 0.0
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(score_resp.status().as_u16(), 200);
    let score: Value = score_resp.json().await.unwrap();
    let ranked = score["ranked"].as_array().unwrap();
    assert_eq!(ranked.len(), 3);
    assert_eq!(score["should_escalate_system2"], true);
    assert_eq!(score["escalation_reason"], "high_policy_entropy");
    for item in ranked {
        assert!(item["causal_prob"].as_f64().is_some());
        assert!(item["predicted_placement"].as_f64().is_some());
        assert!(item["combat_win_prob"].as_f64().is_some());
        assert!(item["expected_hp_delta"].as_f64().is_some());
        assert!(item["fast_policy_prob"].as_f64().is_some());
        assert!(item["fast_policy_entropy"].as_f64().is_some());
        assert!(item["total_score"].as_f64().is_some());
    }

    let transitions = json!([
        {
            "match_id": "srv-m1",
            "vision_t": vec![0.2f32; cfg.vision_dim],
            "hud_t": vec![0.1f32; cfg.hud_dim],
            "action": {"op": "BUY", "slot_index": 0, "x1": 0.35, "y1": 0.36, "x2": 0.5, "y2": 0.9, "is_drag": true, "label": "BUY(0)"},
            "vision_next": vec![0.4f32; cfg.vision_dim],
            "hud_next": vec![0.2f32; cfg.hud_dim],
            "state_changed": true,
            "placement_norm": 0.8,
            "combat_win": 1.0,
            "hp_delta": 0.2,
            "goal_embed": goal_embed,
            "sample_weight": 1.5
        },
        {
            "match_id": "srv-m1",
            "vision_t": vec![-0.2f32; cfg.vision_dim],
            "hud_t": vec![-0.1f32; cfg.hud_dim],
            "action": {"op": "WAIT", "slot_index": -1, "x1": 0.5, "y1": 0.5, "x2": 0.5, "y2": 0.5, "is_drag": false, "label": "WAIT"},
            "vision_next": vec![-0.2f32; cfg.vision_dim],
            "hud_next": vec![-0.1f32; cfg.hud_dim],
            "state_changed": false,
            "placement_norm": 0.2,
            "combat_win": 0.0,
            "hp_delta": -0.2,
            "goal_embed": vec![0.0f32; 128],
            "advantage": -0.5
        }
    ]);
    let train_resp = s
        .http
        .post(format!("{}/v1/jepa/train_step", s.url))
        .bearer_auth("jepa-key")
        .json(&json!({ "transitions": transitions }))
        .send()
        .await
        .unwrap();
    assert_eq!(train_resp.status().as_u16(), 200);
    let step: Value = train_resp.json().await.unwrap();
    assert_eq!(step["step"], 1);
    assert!(step["total_loss"].as_f64().unwrap().is_finite());
}
