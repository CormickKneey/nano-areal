use std::path::{Path, PathBuf};

use archon_core::{HostTensor, MediaInput, MediaMeta, Modality};
use archon_engine::{MediaHash, MediaItem, TokenOutput};
use archon_rl::trajectory::hex;
use archon_rl::{Finish, MediaDir, Trajectory, TrajectoryLog, load_trajectories};

fn scratch(name: &str) -> PathBuf {
    let dir = Path::new(env!("CARGO_TARGET_TMPDIR")).join("archon-rl-store").join(name);
    let _ = std::fs::remove_dir_all(&dir);
    dir
}

fn media(modality: Modality, seed: f32) -> MediaItem {
    let meta = MediaMeta { modality, grid: [1, 2, 3] };
    let data = HostTensor::new(vec![6, 2], (0..12).map(|i| seed + i as f32 / 4.0).collect()).unwrap();
    MediaItem::new(MediaInput { meta, data })
}

fn trajectory(id: &str, media: Vec<MediaItem>) -> Trajectory {
    let tokens = [TokenOutput { id: 7, logprob: -0.25, top: vec![], policy_version: 2 }];
    let mut t = Trajectory::sampled(id.into(), "task".into(), "g".into(), vec![1, 2], media, &tokens, Finish::Stop);
    t.reward = 1.0;
    t
}

fn media_files(dir: &Path) -> usize {
    std::fs::read_dir(dir.join("media")).unwrap().count()
}

#[test]
fn media_dir_round_trips_media_by_content_hash() {
    let dir = MediaDir::new(scratch("media-dir")).unwrap();
    for item in [media(Modality::Image, 0.5), media(Modality::Video, -1.0), media(Modality::Audio, 3.0)] {
        dir.put(&item).unwrap();
        dir.put(&item).unwrap();
        let back = dir.get(item.hash).unwrap();
        assert_eq!((back.hash, back.input.as_ref()), (item.hash, item.input.as_ref()));
    }
}

#[test]
fn media_dir_rejects_missing_and_tampered_media() {
    let root = scratch("media-dir-bad");
    let dir = MediaDir::new(&root).unwrap();
    assert!(dir.get(MediaHash([7; 32])).is_err());
    let (a, b) = (media(Modality::Image, 0.0), media(Modality::Image, 1.0));
    dir.put(&b).unwrap();
    let path = |h: &MediaHash| root.join(format!("{}.safetensors", hex(h)));
    std::fs::rename(path(&b.hash), path(&a.hash)).unwrap();
    let err = dir.get(a.hash).unwrap_err();
    assert!(err.to_string().contains("content does not match its hash"), "{err}");
    std::fs::write(path(&b.hash), b"not safetensors").unwrap();
    assert!(dir.get(b.hash).is_err());
}

#[test]
fn trajectory_log_round_trips_steps_trajectories_and_shared_media() {
    let dir = scratch("log");
    let (a, b) = (media(Modality::Image, 0.0), media(Modality::Video, 1.0));
    let written = [
        (None, trajectory("t0", vec![a.clone()])),
        (Some(3), trajectory("t1", vec![a.clone(), b.clone()])),
        (Some(4), trajectory("t2", vec![])),
    ];
    let mut log = TrajectoryLog::open(&dir).unwrap();
    for (step, t) in &written {
        log.append(t, *step, true).unwrap();
    }
    log.flush().unwrap();
    assert_eq!(media_files(&dir), 2);
    let loaded = load_trajectories(&dir).unwrap();
    assert_eq!(loaded.len(), written.len());
    for ((step, t), (got_step, got)) in written.iter().zip(&loaded) {
        assert_eq!((got_step, got.record(*step)), (step, t.record(*step)));
        for (m, g) in t.media.iter().zip(&got.media) {
            assert_eq!(g.input.as_ref(), m.input.as_ref());
        }
    }
}

#[test]
fn trajectory_log_appends_across_reopens() {
    let dir = scratch("log-reopen");
    for id in ["a", "b"] {
        let mut log = TrajectoryLog::open(&dir).unwrap();
        log.append(&trajectory(id, vec![]), None, true).unwrap();
        log.flush().unwrap();
    }
    let ids: Vec<String> = load_trajectories(&dir).unwrap().into_iter().map(|(_, t)| t.id).collect();
    assert_eq!(ids, ["a", "b"]);
}

#[test]
fn trajectories_logged_without_media_cannot_be_loaded() {
    let dir = scratch("log-no-media");
    let mut log = TrajectoryLog::open(&dir).unwrap();
    log.append(&trajectory("t", vec![media(Modality::Image, 0.0)]), None, false).unwrap();
    log.flush().unwrap();
    assert_eq!(media_files(&dir), 0);
    assert!(load_trajectories(&dir).is_err());
}

#[test]
fn load_trajectories_skips_blank_lines_and_rejects_bad_ones() {
    let dir = scratch("log-lines");
    let mut log = TrajectoryLog::open(&dir).unwrap();
    log.append(&trajectory("t", vec![]), Some(1), true).unwrap();
    log.flush().unwrap();
    let path = dir.join("trajectories.jsonl");
    let line = std::fs::read_to_string(&path).unwrap();
    std::fs::write(&path, format!("\n{line}  \n")).unwrap();
    assert_eq!(load_trajectories(&dir).unwrap().len(), 1);
    std::fs::write(&path, format!("{line}{{\"id\": 1}}\n")).unwrap();
    assert!(load_trajectories(&dir).is_err());
    let mut invalid: serde_json::Value = serde_json::from_str(&line).unwrap();
    invalid["prompt_len"] = 0.into();
    std::fs::write(&path, format!("{invalid}\n")).unwrap();
    assert!(load_trajectories(&dir).is_err());
    assert!(load_trajectories(&scratch("log-missing")).is_err());
}
