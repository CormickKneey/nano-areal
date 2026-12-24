use std::collections::BTreeMap;

use archon_core::{Error, HostTensor, MediaInput, MediaMeta, Modality};
use archon_engine::{FinishReason, MediaHash, MediaItem, TokenOutput};
use archon_rl::trajectory::{hex, parse_hex};
use archon_rl::{Finish, Record, Trajectory, Truncation};

fn tokens(ids: &[u32], versions: &[u64]) -> Vec<TokenOutput> {
    ids.iter()
        .zip(versions)
        .map(|(&id, &v)| TokenOutput { id, logprob: -(id as f32) / 8.0, top: vec![], policy_version: v })
        .collect()
}

fn image(seed: f32) -> MediaItem {
    let meta = MediaMeta { modality: Modality::Image, grid: [1, 2, 2] };
    let data = HostTensor::new(vec![4, 3], (0..12).map(|i| seed + i as f32).collect()).unwrap();
    MediaItem::new(MediaInput { meta, data })
}

fn sampled(finish: Finish, versions: &[u64]) -> Trajectory {
    let ids: Vec<u32> = (10..10 + versions.len() as u32).collect();
    Trajectory::sampled(
        "s5".into(),
        "t".into(),
        "g".into(),
        vec![1, 2],
        vec![image(0.5)],
        &tokens(&ids, versions),
        finish,
    )
}

#[test]
fn sampled_trajectory_is_prompt_then_completion_with_per_token_sampling_data() {
    let t = sampled(Finish::Stop, &[3, 4, 4]);
    assert_eq!((t.id.as_str(), t.task.as_str(), t.group.as_str()), ("s5", "t", "g"));
    assert_eq!((t.tokens.as_slice(), t.prompt_len, t.completion_len()), (&[1, 2, 10, 11, 12][..], 2, 3));
    assert_eq!(t.mask, [1.0; 3]);
    assert_eq!(t.logprobs, [-1.25, -1.375, -1.5]);
    assert_eq!(t.versions, [3, 4, 4]);
    assert_eq!((t.reward, t.advantage, t.info.is_empty(), t.text.as_str()), (0.0, None, true, ""));
    assert_eq!(t.media.len(), 1);
    t.validate().unwrap();
}

#[test]
fn finish_follows_the_engine_finish_reason() {
    for (reason, finish) in [
        (FinishReason::Stop(7), Finish::Stop),
        (FinishReason::Length, Finish::Length),
        (FinishReason::Abort, Finish::Abort),
    ] {
        assert_eq!(Finish::from(reason), finish);
    }
}

type HeadCase = (&'static [u64], &'static [f32], Option<u64>, bool);

type Corruption = (&'static str, fn(&mut Trajectory));

#[test]
fn head_version_is_the_oldest_version_among_trained_tokens() {
    let cases: [HeadCase; 6] = [
        (&[3, 4], &[1.0, 1.0], Some(3), true),
        (&[3, 4], &[0.0, 1.0], Some(4), false),
        (&[5, 2, 5], &[1.0, 1.0, 1.0], Some(2), true),
        (&[6, 6], &[1.0, 1.0], Some(6), false),
        (&[3, 4], &[0.0, 0.0], None, false),
        (&[], &[], None, false),
    ];
    for (versions, mask, head, mixed) in cases {
        let mut t = sampled(Finish::Stop, versions);
        t.mask = mask.to_vec();
        assert_eq!((t.head_version(), t.mixed_versions()), (head, mixed), "{versions:?} {mask:?}");
    }
}

#[test]
fn truncation_policy_zeroes_the_reward_of_length_finished_trajectories() {
    for finish in [Finish::Stop, Finish::Length, Finish::Abort] {
        for policy in [Truncation::ZeroReward, Truncation::Keep] {
            let mut t = sampled(finish, &[0]);
            t.reward = 1.0;
            let truncated = finish == Finish::Length;
            assert_eq!((t.truncated(), t.apply_truncation(policy)), (truncated, truncated));
            let zeroed = truncated && policy == Truncation::ZeroReward;
            assert_eq!(t.reward, if zeroed { 0.0 } else { 1.0 }, "{finish:?} {policy:?}");
        }
    }
    assert_eq!(Truncation::default(), Truncation::ZeroReward);
}

#[test]
fn validate_rejects_inconsistent_trajectories() {
    let edits: [Corruption; 6] = [
        ("prompt_len out of range", |t| t.prompt_len = 0),
        ("prompt_len out of range", |t| t.prompt_len = t.tokens.len() + 1),
        ("3 completion tokens but 2 mask / 3 logprobs / 3 versions", |t| {
            t.mask.pop();
        }),
        ("3 completion tokens but 3 mask / 4 logprobs / 3 versions", |t| t.logprobs.push(0.0)),
        ("3 completion tokens but 3 mask / 3 logprobs / 0 versions", |t| t.versions.clear()),
        ("4 completion tokens but 3 mask / 3 logprobs / 3 versions", |t| t.tokens.push(9)),
    ];
    for (why, edit) in edits {
        let mut t = sampled(Finish::Stop, &[0, 0, 0]);
        edit(&mut t);
        let err = t.validate().unwrap_err();
        assert!(matches!(err, Error::Invalid(_)), "{err}");
        assert_eq!(err.to_string(), Error::invalid(format!("trajectory s5: {why}")).to_string());
    }
    let mut prompt_only = sampled(Finish::Stop, &[]);
    prompt_only.validate().unwrap();
    prompt_only.prompt_len = prompt_only.tokens.len();
    prompt_only.validate().unwrap();
}

#[test]
fn to_sample_carries_the_trajectory_into_training() {
    let mut t = sampled(Finish::Stop, &[3, 4]);
    t.reward = 0.5;
    t.advantage = Some(-1.0);
    t.mask[1] = 0.0;
    let s = t.to_sample();
    assert_eq!((s.tokens, s.prompt_len, s.mask), (t.tokens.clone(), 2, vec![1.0, 0.0]));
    assert_eq!(s.behavior.as_deref(), Some(&t.logprobs[..]));
    assert_eq!((s.reward, s.group.as_deref(), s.advantage), (0.5, Some("g"), Some(-1.0)));
    assert_eq!(s.media.iter().map(|m| m.hash).collect::<Vec<_>>(), [t.media[0].hash]);
}

#[test]
fn records_round_trip_through_json_and_media_resolution() {
    let mut t = sampled(Finish::Length, &[3, 4]);
    t.reward = 1.0;
    t.advantage = Some(0.25);
    t.info = BTreeMap::from([("turns".to_string(), 2.0)]);
    t.text = "two".into();
    for step in [None, Some(7)] {
        let record = t.record(step);
        assert_eq!(record.step, step);
        assert_eq!(record.media, [hex(&t.media[0].hash)]);
        let json = serde_json::to_value(&record).unwrap();
        assert_eq!(json.get("step").is_some(), step.is_some());
        assert_eq!(json["finish"], "length");
        let parsed: Record = serde_json::from_value(json).unwrap();
        assert_eq!(parsed, record);
        let media = t.media[0].clone();
        let back = Trajectory::from_record(parsed, |h| {
            assert_eq!(h, media.hash);
            Ok(media.clone())
        })
        .unwrap();
        assert_eq!(back.record(step), record);
    }
}

#[test]
fn records_default_their_optional_fields() {
    let json = serde_json::json!({
        "id": "a", "task": "t", "group": "g", "tokens": [1, 2], "prompt_len": 1, "media": [],
        "mask": [1.0], "logprobs": [-0.5], "versions": [0], "finish": "stop", "reward": 0.0,
    });
    let r: Record = serde_json::from_value(json).unwrap();
    assert_eq!((r.step, r.advantage, r.info.is_empty(), r.text.as_str()), (None, None, true, ""));
    Trajectory::from_record(r, |_| unreachable!()).unwrap();
}

#[test]
fn from_record_rejects_invalid_records_and_unresolved_media() {
    let t = sampled(Finish::Stop, &[0]);
    let mut short = t.record(None);
    short.logprobs.clear();
    let err = Trajectory::from_record(short, |_| Ok(image(0.5))).unwrap_err();
    assert_eq!(
        err.to_string(),
        Error::invalid("trajectory s5: 1 completion tokens but 1 mask / 0 logprobs / 1 versions").to_string()
    );

    let mut bad_hash = t.record(None);
    bad_hash.media = vec!["zz".into()];
    let err = Trajectory::from_record(bad_hash, |_| unreachable!()).unwrap_err();
    assert_eq!(err.to_string(), Error::invalid("bad media hash \"zz\"").to_string());

    let err = Trajectory::from_record(t.record(None), |_| Err(Error::invalid("gone"))).unwrap_err();
    assert_eq!(err.to_string(), Error::invalid("gone").to_string());
}

#[test]
fn media_hashes_are_64_lowercase_hex_digits() {
    let h = MediaHash(std::array::from_fn(|i| (i * 37) as u8 ^ 0xa5));
    let s = hex(&h);
    assert_eq!(s.len(), 64);
    assert!(s.chars().all(|c| c.is_ascii_digit() || ('a'..='f').contains(&c)), "{s}");
    assert_eq!(parse_hex(&s).unwrap(), h);
    assert_eq!(parse_hex(&s.to_uppercase()).unwrap(), h);
    assert_eq!(hex(&MediaHash([0; 32])), "0".repeat(64));
    let invalid = ["", "zz", &s[..62], &format!("{s}00"), &format!("{}g", &s[..63])];
    for bad in invalid {
        let err = parse_hex(bad).unwrap_err();
        assert!(matches!(err, Error::Invalid(_)), "{bad}: {err}");
    }
}

#[test]
fn finish_and_truncation_serialize_as_lowercase_names() {
    let names = [(Finish::Stop, "stop"), (Finish::Length, "length"), (Finish::Abort, "abort")];
    for (finish, name) in names {
        assert_eq!(serde_json::to_value(finish).unwrap(), name);
    }
    for (policy, name) in [(Truncation::ZeroReward, "zero_reward"), (Truncation::Keep, "keep")] {
        assert_eq!(serde_json::to_value(policy).unwrap(), name);
        assert_eq!(serde_json::from_value::<Truncation>(name.into()).unwrap(), policy);
    }
}
