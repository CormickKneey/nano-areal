use std::path::Path;

use archon_conformance::fixture_dir;
use archon_conformance::processor::{self, request_inputs};
use serde_json::Value;

const PROCESSOR_FIXTURES: [&str; 2] = ["processor/qwen3-vl", "processor/qwen2.5-omni"];

fn cases(dir: &Path) -> Value {
    serde_json::from_str(&std::fs::read_to_string(dir.join("cases.json")).unwrap()).unwrap()
}

fn media_case<'a>(cases: &'a Value, kind: &str, name: &str, backend: &str) -> &'a Value {
    let list = cases[format!("{kind}s")].as_array().unwrap();
    list.iter().find(|c| c["name"] == name && c["backend"].as_str().is_none_or(|b| b == backend)).unwrap()
}

fn grid(case: &Value) -> [usize; 3] {
    let dims: Vec<usize> = case["grid"].as_array().unwrap().iter().map(|d| d.as_u64().unwrap() as usize).collect();
    dims.try_into().unwrap()
}

fn sha(case: &Value) -> String {
    case["pixel_values_sha256"].as_str().unwrap().to_string()
}

#[test]
fn qwen3_vl_processor_matches_hf() {
    let report = processor::check_fixture(fixture_dir("processor/qwen3-vl")).unwrap();
    eprint!("{}", report.details());
    report.assert_ok();
}

#[test]
fn qwen2_5_omni_processor_matches_hf() {
    let report = processor::check_fixture(fixture_dir("processor/qwen2.5-omni")).unwrap();
    eprint!("{}", report.details());
    report.assert_ok();
}

#[test]
fn request_inputs_are_the_chat_ids_and_its_media_in_order() {
    for fixture in PROCESSOR_FIXTURES {
        let dir = fixture_dir(fixture);
        let cases = cases(&dir);
        for chat in cases["chats"].as_array().unwrap() {
            let name = chat["name"].as_str().unwrap();
            let got = request_inputs(&dir, name).unwrap();
            let ids: Vec<u32> =
                chat["input_ids"].as_array().unwrap().iter().map(|t| t.as_u64().unwrap() as u32).collect();
            assert_eq!(got.ids, ids, "{fixture}/{name}");
            let want: Vec<([usize; 3], String)> = chat["media"]
                .as_array()
                .unwrap()
                .iter()
                .flat_map(|r| r.as_str().unwrap().split('+'))
                .map(|r| {
                    let (kind, id) = r.split_once(':').unwrap();
                    let case = media_case(&cases, kind, id, "torchvision");
                    (grid(case), sha(case))
                })
                .collect();
            assert_eq!(got.media, want, "{fixture}/{name}");
        }
    }
}

#[test]
fn request_inputs_use_the_chat_image_backend() {
    let dir = fixture_dir("processor/qwen3-vl");
    let cases = cases(&dir);
    let req = request_inputs(&dir, "image").unwrap();
    let (torchvision, pil) = (media_case(&cases, "image", "a", "torchvision"), media_case(&cases, "image", "a", "pil"));
    assert_eq!(req.ids.len(), 84);
    assert_eq!(req.media, vec![([1, 14, 20], sha(torchvision))]);
    assert_ne!(sha(torchvision), sha(pil));
}

#[test]
fn request_inputs_split_a_video_soundtrack_into_video_then_audio() {
    let req = request_inputs(&fixture_dir("processor/qwen2.5-omni"), "video_audio").unwrap();
    let grids: Vec<[usize; 3]> = req.media.iter().map(|m| m.0).collect();
    assert_eq!(grids, [[3, 20, 28], [1200, 1, 1]]);
}

#[test]
fn request_inputs_of_a_text_chat_have_no_media() {
    let req = request_inputs(&fixture_dir("processor/qwen3-vl"), "text_system").unwrap();
    assert_eq!((req.ids.len(), req.media.len()), (32, 0));
}

#[test]
fn request_inputs_reject_unknown_chats_and_fixtures() {
    let err = request_inputs(&fixture_dir("processor/qwen3-vl"), "no_such_chat").err().unwrap();
    assert!(err.to_string().contains("no chats case \"no_such_chat\""), "{err}");
    let missing = fixture_dir("processor/no-such-family");
    let err = request_inputs(&missing, "image").err().unwrap();
    assert!(err.to_string().contains("cases.json"), "{err}");
}
