use archon_core::{HostTensor, MediaInput, MediaMeta, Modality};
use archon_engine::{MediaItem, TokenOutput, Usage, Weights};
use archon_rl::{EpisodeBuilder, EpisodeRecorder, Finish, RecorderConfig, RecorderStats};
use archon_server::{ChoiceEnd, ChoiceRecord, Dialect, Finish as ServedFinish, Interaction, InteractionSink};

fn toks(ids: &[u32], version: u64) -> Vec<TokenOutput> {
    ids.iter().map(|&id| TokenOutput { id, logprob: -(id as f32), top: vec![], policy_version: version }).collect()
}

fn image(seed: f32) -> MediaItem {
    let meta = MediaMeta { modality: Modality::Image, grid: [1, 2, 2] };
    MediaItem::new(MediaInput { meta, data: HostTensor::new(vec![4, 3], vec![seed; 12]).unwrap() })
}

#[test]
fn turns_that_extend_the_previous_sequence_chain_into_one_trajectory() {
    let mut b = EpisodeBuilder::new();
    b.push(&[1, 2], &[], &toks(&[3, 4], 0), Finish::Stop);
    b.push(&[1, 2, 3, 4, 5, 6], &[], &toks(&[7], 1), Finish::Length);
    b.push(&[1, 9], &[], &toks(&[8], 1), Finish::Stop);
    assert_eq!((b.turns(), b.segments()), (3, 2));
    let t = b.finish("ep", "task", "g", 0.5);
    assert_eq!(t.len(), 2);
    assert_eq!((t[0].id.as_str(), t[0].task.as_str()), ("ep.0", "task"));
    assert_eq!(t[0].tokens, [1, 2, 3, 4, 5, 6, 7]);
    assert_eq!(t[0].prompt_len, 2);
    assert_eq!(t[0].mask, [1.0, 1.0, 0.0, 0.0, 1.0]);
    assert_eq!(t[0].logprobs, [-3.0, -4.0, 0.0, 0.0, -7.0]);
    assert_eq!(t[0].versions, [0, 0, 0, 0, 1]);
    assert_eq!((t[0].finish, t[0].head_version(), t[0].mixed_versions()), (Finish::Length, Some(0), true));
    assert_eq!(t[0].info["turns"], 2.0);
    assert_eq!((t[1].id.as_str(), t[1].tokens.as_slice(), t[1].prompt_len), ("ep.1", &[1, 9, 8][..], 2));
    assert_eq!((t[1].finish, t[1].info["turns"]), (Finish::Stop, 1.0));
    for x in &t {
        x.validate().unwrap();
        assert_eq!((x.reward, x.group.as_str(), x.advantage), (0.5, "g", None));
    }
}

#[test]
fn a_turn_whose_prompt_is_exactly_the_previous_sequence_adds_no_environment_tokens() {
    let mut b = EpisodeBuilder::new();
    b.push(&[1], &[], &toks(&[2], 0), Finish::Stop);
    b.push(&[1, 2], &[], &toks(&[3], 1), Finish::Stop);
    let t = b.finish("ep", "task", "g", 1.0);
    assert_eq!((t.len(), t[0].tokens.as_slice(), t[0].mask.as_slice()), (1, &[1, 2, 3][..], &[1.0, 1.0][..]));
    assert_eq!(t[0].versions, [0, 1]);
}

#[test]
fn environment_tokens_take_the_version_of_the_last_sampled_token() {
    let mut b = EpisodeBuilder::new();
    b.push(&[1], &[], &[], Finish::Stop);
    b.push(&[1, 5], &[], &toks(&[6], 2), Finish::Stop);
    b.push(&[1, 5, 6, 7], &[], &toks(&[8], 3), Finish::Stop);
    let t = b.finish("ep", "task", "g", 1.0);
    assert_eq!(t.len(), 1);
    assert_eq!((t[0].tokens.as_slice(), t[0].versions.as_slice()), (&[1, 5, 6, 7, 8][..], &[0, 2, 2, 3][..]));
    assert_eq!(t[0].mask, [0.0, 1.0, 0.0, 1.0]);
}

#[test]
fn a_turn_starts_a_new_segment_unless_its_prompt_and_media_extend_the_previous() {
    let (a, b) = (image(0.0), image(1.0));
    let cases: [(&[u32], Vec<MediaItem>, usize); 6] = [
        (&[1, 2, 3, 4], vec![a.clone()], 1),
        (&[1, 2, 3, 4, 9], vec![a.clone(), b.clone()], 1),
        (&[1, 2], vec![a.clone()], 2),
        (&[1, 2, 3], vec![a.clone()], 1),
        (&[1, 2, 5, 4], vec![a.clone()], 2),
        (&[1, 2, 3, 4], vec![b.clone()], 2),
    ];
    for (prompt, media, segments) in cases {
        let mut builder = EpisodeBuilder::new();
        builder.push(&[1, 2], std::slice::from_ref(&a), &toks(&[3], 0), Finish::Stop);
        builder.push(prompt, &media, &toks(&[8], 0), Finish::Stop);
        assert_eq!(builder.segments(), segments, "{prompt:?}");
        let last = builder.finish("ep", "t", "g", 0.0).pop().unwrap();
        assert_eq!(
            last.media.iter().map(|m| m.hash).collect::<Vec<_>>(),
            media.iter().map(|m| m.hash).collect::<Vec<_>>()
        );
    }
}

#[test]
fn an_empty_episode_has_no_trajectories() {
    let b = EpisodeBuilder::new();
    assert_eq!((b.turns(), b.segments()), (0, 0));
    assert!(b.finish("ep", "t", "g", 1.0).is_empty());
}

fn interaction(episode: Option<&str>, prompt: &[u32], sampled: &[u32]) -> Interaction {
    let end = ChoiceEnd {
        finish: ServedFinish::Stop,
        stop_reason: None,
        tool_calls: vec![],
        usage: Usage { prompt_tokens: prompt.len(), completion_tokens: sampled.len(), cached_tokens: 0 },
    };
    Interaction {
        id: format!("req-{}", prompt.len()),
        dialect: Dialect::OpenAi,
        episode: episode.map(str::to_string),
        weights: Weights::Policy,
        record: true,
        temperature: 1.0,
        prompt: prompt.to_vec(),
        media: vec![],
        choices: vec![ChoiceRecord { content: String::new(), tokens: toks(sampled, 0), end: Some(end) }],
    }
}

fn recorded(stats: RecorderStats) -> (u64, u64, u64, u64, u64) {
    (stats.recorded, stats.evicted, stats.skipped_base, stats.skipped_opt_out, stats.skipped_temperature)
}

#[test]
fn recorder_chains_the_turns_of_a_tagged_episode() {
    let r = EpisodeRecorder::new();
    r.record(interaction(Some("ep"), &[1, 2], &[3]));
    r.record(interaction(Some("ep"), &[1, 2, 3, 4], &[5]));
    r.record(interaction(Some("other"), &[1], &[2]));
    assert_eq!(r.open(), 2);
    let t = r.finish("ep", "task", "g", 1.0);
    assert_eq!(t.len(), 1);
    assert_eq!((t[0].id.as_str(), t[0].tokens.as_slice(), t[0].info["turns"]), ("ep.0", &[1, 2, 3, 4, 5][..], 2.0));
    assert_eq!(r.open(), 1);
    assert!(r.finish("ep", "task", "g", 1.0).is_empty());
    assert!(r.discard("other"));
    assert!(!r.discard("other"));
    assert_eq!((r.open(), recorded(r.stats())), (0, (3, 0, 0, 0, 0)));
}

#[test]
fn recorder_ignores_interactions_without_an_episode_or_a_finished_choice() {
    let r = EpisodeRecorder::new();
    r.record(interaction(None, &[1], &[2]));
    let mut unfinished = interaction(Some("ep"), &[1], &[2]);
    unfinished.choices[0].end = None;
    r.record(unfinished);
    let mut no_choice = interaction(Some("ep"), &[1], &[2]);
    no_choice.choices.clear();
    r.record(no_choice);
    assert_eq!((r.open(), recorded(r.stats())), (0, (0, 0, 0, 0, 0)));

    let untagged = EpisodeRecorder::with_config(RecorderConfig { untagged: true, ..Default::default() });
    untagged.record(interaction(None, &[1], &[2]));
    assert_eq!(untagged.open(), 1);
    assert_eq!(untagged.finish("req-1", "t", "g", 0.0).len(), 1);
}

#[test]
fn recorder_skips_base_weights_opt_outs_and_other_temperatures() {
    let r = EpisodeRecorder::with_config(RecorderConfig { temperature: Some(0.7), ..Default::default() });
    let with = |edit: fn(&mut Interaction)| {
        let mut i = interaction(Some("ep"), &[1], &[2]);
        i.temperature = 0.7;
        edit(&mut i);
        i
    };
    r.record(with(|i| i.weights = Weights::Base));
    r.record(with(|i| i.record = false));
    r.record(with(|i| i.temperature = 1.0));
    assert_eq!((r.open(), recorded(r.stats())), (0, (0, 0, 1, 1, 1)));
    r.record(with(|i| i.temperature = 0.700_000_5));
    assert_eq!((r.open(), recorded(r.stats())), (1, (1, 0, 1, 1, 1)));
}

#[test]
fn recorder_maps_served_finishes_to_trajectory_finishes() {
    let r = EpisodeRecorder::new();
    for (episode, served, finish) in [
        ("stop", ServedFinish::Stop, Finish::Stop),
        ("tools", ServedFinish::ToolCalls, Finish::Stop),
        ("length", ServedFinish::Length, Finish::Length),
    ] {
        let mut i = interaction(Some(episode), &[1], &[2]);
        i.choices[0].end.as_mut().unwrap().finish = served;
        r.record(i);
        assert_eq!(r.finish(episode, "t", "g", 0.0)[0].finish, finish, "{episode}");
    }
}

#[test]
fn recorder_capacity_evicts_the_oldest_open_episodes() {
    let r = EpisodeRecorder::with_config(RecorderConfig { capacity: Some(2), ..Default::default() });
    for e in ["a", "b", "c"] {
        r.record(interaction(Some(e), &[1], &[2]));
    }
    assert_eq!((r.open(), r.stats().evicted), (2, 1));
    assert!(r.finish("a", "t", "g", 0.0).is_empty());
    r.record(interaction(Some("b"), &[1, 2], &[3]));
    r.record(interaction(Some("d"), &[1], &[2]));
    assert_eq!((r.open(), r.stats().evicted), (2, 2));
    assert!(r.finish("b", "t", "g", 0.0).is_empty());
    assert_eq!(r.finish("c", "t", "g", 0.0).len(), 1);
    assert_eq!(r.finish("d", "t", "g", 0.0).len(), 1);
}
