//! `EngineHandle` plumbing on the reference backend: streams carry what the
//! synchronous engine produces, dropped streams abort, shutdown aborts.

use std::path::PathBuf;
use std::sync::Arc;
use std::time::{Duration, Instant};

use archon_core::{DType, Model, Result};
use archon_engine::{
    Engine, EngineConfig, EngineHandle, Event, FinishReason, Request, RequestId, SamplingParams, TokenOutput,
};
use archon_models::LoadOptions;
use archon_reference::Reference;

fn load() -> Result<Arc<dyn Model<Reference>>> {
    let dir = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../fixtures/tiny-qwen3-vl");
    archon_models::load::<Reference>(dir, &LoadOptions { dtype: DType::F32 }).map(Arc::from)
}

fn config() -> EngineConfig {
    EngineConfig { block_size: 4, num_blocks: Some(64), max_batched_tokens: 24, ..EngineConfig::default() }
}

fn request(i: u32, max_tokens: usize) -> Request {
    let prompt = (1..=12 + 3 * i).map(|t| (t * 37 + i) % 490).collect();
    Request::new(prompt, Vec::new(), SamplingParams { ignore_eos: true, ..SamplingParams::greedy(max_tokens) })
}

/// The synchronous engine serving `requests` together.
fn direct(requests: &[Request]) -> Vec<Vec<TokenOutput>> {
    let mut engine = Engine::new(load().unwrap(), config()).unwrap();
    for (i, r) in requests.iter().enumerate() {
        engine.add_request(RequestId(i as u64), r.clone()).unwrap();
    }
    let mut out = vec![Vec::new(); requests.len()];
    while engine.has_work() {
        for o in engine.step().unwrap() {
            if let Event::Token(t) = o.event {
                out[o.id.0 as usize].push(t);
            }
        }
    }
    out
}

fn wait_idle(handle: &EngineHandle) {
    let start = Instant::now();
    loop {
        let s = handle.stats();
        if s.running == 0 && s.waiting == 0 && s.kv_blocks_used == 0 {
            return;
        }
        assert!(start.elapsed() < Duration::from_secs(10), "engine never went idle: {s:?}");
        std::thread::sleep(Duration::from_millis(5));
    }
}

#[test]
fn blocking_streams_match_the_engine() {
    let requests: Vec<Request> = (0..3).map(|i| request(i, 5)).collect();
    let want = direct(&requests);
    let handle = EngineHandle::spawn(config(), load).unwrap();
    assert_eq!(handle.info().vocab_size, 512);
    let streams: Vec<_> = requests.iter().map(|r| handle.submit(r.clone())).collect();
    for (stream, want) in streams.into_iter().zip(want) {
        let done = stream.blocking_collect().unwrap();
        assert_eq!(done.tokens, want);
        assert_eq!(done.finish, FinishReason::Length);
        assert_eq!(done.usage.completion_tokens, 5);
    }
    wait_idle(&handle);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn async_streams_match_the_engine() {
    let requests: Vec<Request> = (0..4).map(|i| request(i, 4)).collect();
    let want = direct(&requests);
    let handle = EngineHandle::spawn(config(), load).unwrap();
    let tasks: Vec<_> = requests.into_iter().map(|r| tokio::spawn(handle.submit(r).collect())).collect();
    for (task, want) in tasks.into_iter().zip(want) {
        assert_eq!(task.await.unwrap().unwrap().tokens, want);
    }
}

#[test]
fn invalid_requests_fail_alone() {
    let handle = EngineHandle::spawn(config(), load).unwrap();
    let mut bad = handle.submit(Request::new(Vec::new(), Vec::new(), SamplingParams::greedy(4)));
    assert!(matches!(bad.blocking_recv(), Some(Event::Error(_))));
    assert!(bad.blocking_recv().is_none());
    let out_of_vocab = handle.submit(Request::new(vec![1, 512], Vec::new(), SamplingParams::greedy(4)));
    assert!(out_of_vocab.blocking_collect().is_err());
    assert_eq!(handle.submit(request(0, 3)).blocking_collect().unwrap().tokens.len(), 3);
}

#[test]
fn dropping_a_stream_aborts_its_request() {
    let handle = EngineHandle::spawn(config(), load).unwrap();
    let mut stream = handle.submit(request(1, 40));
    assert!(matches!(stream.blocking_recv(), Some(Event::Token(_))));
    drop(stream);
    wait_idle(&handle);
    assert!(handle.stats().generated_tokens < 40);

    let mut stream = handle.submit(request(2, 40));
    stream.abort();
    let mut last = None;
    while let Some(e) = stream.blocking_recv() {
        last = Some(e);
    }
    assert!(matches!(last, Some(Event::Finished { reason: FinishReason::Abort, .. })), "{last:?}");
    wait_idle(&handle);
}

#[test]
fn shutdown_aborts_live_requests() {
    let handle = EngineHandle::spawn(config(), load).unwrap();
    let mut stream = handle.submit(request(0, 200));
    assert!(matches!(stream.blocking_recv(), Some(Event::Token(_))));
    drop(handle);
    let mut last = None;
    while let Some(e) = stream.blocking_recv() {
        last = Some(e);
    }
    assert!(matches!(last, Some(Event::Finished { reason: FinishReason::Abort, .. })), "{last:?}");
}

#[test]
fn load_errors_reach_the_caller() {
    let err = EngineHandle::spawn::<Reference, _>(config(), || Err(archon_core::Error::invalid("no weights")));
    assert!(err.is_err());
}

/// Jobs run on the engine thread between steps; an adapter swap stamps the
/// new policy version on later tokens.
#[test]
fn jobs_and_adapter_swaps() {
    let handle = EngineHandle::spawn(config(), load).unwrap();
    let version = handle.job(|e: &mut Engine<Reference>| e.policy_version()).blocking_wait().unwrap();
    assert_eq!(version, 0);
    handle.set_adapter::<Reference>(None, 3).blocking_wait().unwrap().unwrap();
    let done = handle.submit(request(0, 3)).blocking_collect().unwrap();
    assert!(done.tokens.iter().all(|t| t.policy_version == 3), "{:?}", done.tokens);
    let stats = handle.job(|e: &mut Engine<Reference>| e.stats()).blocking_wait().unwrap();
    assert_eq!((stats.policy_version, stats.adapter_swaps), (3, 1));
    wait_idle(&handle);
}

#[test]
fn idle_jobs_wait_for_requests() {
    let handle = EngineHandle::spawn(config(), load).unwrap();
    // Park the engine in a job so the request and the idle job queue behind it.
    let gate = handle.job(|_: &mut Engine<Reference>| std::thread::sleep(Duration::from_millis(50)));
    let stream = handle.submit(request(0, 6));
    let idle = handle.idle_job(None, |e: &mut Engine<Reference>| (e.has_work(), e.stats().generated_tokens));
    gate.blocking_wait().unwrap();
    let (busy, generated) = idle.blocking_wait().unwrap();
    assert!(!busy, "an idle job ran while a request was live");
    assert_eq!(generated, 6, "the idle job ran before the request finished");
    assert_eq!(stream.blocking_collect().unwrap().tokens.len(), 6);

    // A due deadline runs it between two steps instead.
    let gate = handle.job(|_: &mut Engine<Reference>| std::thread::sleep(Duration::from_millis(20)));
    let stream = handle.submit(request(1, 40));
    let due = handle.idle_job(Some(Duration::ZERO), |e: &mut Engine<Reference>| e.has_work());
    gate.blocking_wait().unwrap();
    assert!(due.blocking_wait().unwrap(), "a due idle job waited for the request");
    assert_eq!(stream.blocking_collect().unwrap().tokens.len(), 40);
    wait_idle(&handle);
}
