//! [`EngineHandle`]: the engine on its own thread, fed through channels.

use std::any::Any;
use std::collections::HashMap;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::mpsc::{self, Receiver, Sender, TryRecvError};
use std::sync::{Arc, Mutex};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

use archon_core::{Adapter, Backend, Error, Model, Result};
use tokio::sync::mpsc::{UnboundedReceiver, UnboundedSender, unbounded_channel};
use tokio::sync::oneshot;

use crate::config::EngineConfig;
use crate::engine::{Engine, EngineInfo, EngineStats};
use crate::request::{Event, FinishReason, Output, Request, RequestId, TokenOutput, Usage};

enum Command {
    Submit {
        id: RequestId,
        request: Request,
        events: UnboundedSender<Event>,
    },
    Abort(RequestId),
    /// A [`Job<B>`], type-erased so the handle is not generic.
    Job(Box<dyn Any + Send>),
    /// A job run once no request is queued or running (or at `deadline`).
    IdleJob {
        job: Box<dyn Any + Send>,
        deadline: Option<Instant>,
    },
    Shutdown,
}

type Job<B> = Box<dyn FnOnce(&mut Engine<B>) + Send>;

/// The result of [`EngineHandle::job`].
pub struct JobResult<R>(oneshot::Receiver<R>);

impl<R> JobResult<R> {
    fn lost() -> Error {
        Error::invalid("the engine stopped, or runs another backend, before the job ran")
    }

    pub async fn wait(self) -> Result<R> {
        self.0.await.map_err(|_| Self::lost())
    }

    /// [`wait`](Self::wait) for synchronous callers (panics inside an async
    /// runtime).
    pub fn blocking_wait(self) -> Result<R> {
        self.0.blocking_recv().map_err(|_| Self::lost())
    }
}

/// A running engine. One thread owns the model and every GPU call (MLX
/// streams are per thread); callers on any thread or async task submit
/// requests and read their event streams. Cloning shares the engine; it
/// shuts down (aborting live requests) when the last clone drops.
#[derive(Clone)]
pub struct EngineHandle {
    inner: Arc<Inner>,
}

struct Inner {
    tx: Sender<Command>,
    next_id: AtomicU64,
    stats: Arc<Mutex<EngineStats>>,
    info: EngineInfo,
    thread: Mutex<Option<JoinHandle<()>>>,
}

impl Drop for Inner {
    fn drop(&mut self) {
        let _ = self.tx.send(Command::Shutdown);
        if let Some(t) = self.thread.lock().map(|mut t| t.take()).unwrap_or(None) {
            let _ = t.join();
        }
    }
}

impl EngineHandle {
    /// Start the engine thread: `loader` builds the model on it, then the
    /// engine serves until the handle drops. Load errors are returned here.
    pub fn spawn<B, F>(cfg: EngineConfig, loader: F) -> Result<Self>
    where
        B: Backend,
        F: FnOnce() -> Result<Arc<dyn Model<B>>> + Send + 'static,
    {
        let (tx, rx) = mpsc::channel();
        let (ready_tx, ready_rx) = mpsc::sync_channel(1);
        let stats = Arc::new(Mutex::new(EngineStats::default()));
        let shared = stats.clone();
        let thread = std::thread::Builder::new().name("archon-engine".into()).spawn(move || {
            match loader().and_then(|model| Engine::new(model, cfg)) {
                Ok(engine) => {
                    *shared.lock().unwrap_or_else(|p| p.into_inner()) = engine.stats();
                    let _ = ready_tx.send(Ok(engine.info()));
                    serve(engine, rx, &shared);
                }
                Err(e) => {
                    let _ = ready_tx.send(Err(e));
                }
            }
        })?;
        let info = match ready_rx.recv() {
            Ok(Ok(info)) => info,
            Ok(Err(e)) => {
                let _ = thread.join();
                return Err(e);
            }
            Err(_) => return Err(Error::invalid("engine thread panicked while loading")),
        };
        let inner = Inner { tx, next_id: AtomicU64::new(0), stats, info, thread: Mutex::new(Some(thread)) };
        Ok(Self { inner: Arc::new(inner) })
    }

    pub fn info(&self) -> &EngineInfo {
        &self.inner.info
    }

    /// Stats as of the engine's last step.
    pub fn stats(&self) -> EngineStats {
        self.inner.stats.lock().unwrap_or_else(|p| p.into_inner()).clone()
    }

    /// Queue `request`; its events arrive on the returned stream (an invalid
    /// request yields a single [`Event::Error`]). Dropping the stream before
    /// its last event aborts the request.
    pub fn submit(&self, request: Request) -> RequestStream {
        let id = RequestId(self.inner.next_id.fetch_add(1, Ordering::Relaxed));
        let (events, rx) = unbounded_channel();
        // A stopped engine drops `events`, which ends the stream.
        let _ = self.inner.tx.send(Command::Submit { id, request, events });
        RequestStream { id, rx, tx: self.inner.tx.clone(), done: false }
    }

    /// Run `f` on the engine thread between two steps (requests make no
    /// progress meanwhile). `B` must be the engine's backend. Use it for
    /// work that needs the engine's model or GPU stream: adapter swaps,
    /// training micro-steps. `f` must not abort or finish requests (their
    /// events would not be delivered); use [`RequestStream::abort`].
    pub fn job<B, R, F>(&self, f: F) -> JobResult<R>
    where
        B: Backend,
        R: Send + 'static,
        F: FnOnce(&mut Engine<B>) -> R + Send + 'static,
    {
        let (tx, rx) = oneshot::channel();
        let job: Job<B> = Box::new(move |engine| {
            let _ = tx.send(f(engine));
        });
        let _ = self.inner.tx.send(Command::Job(Box::new(job)));
        JobResult(rx)
    }

    /// Like [`job`](Self::job), but inference first: `f` runs only when no
    /// request is queued or running, so serving never waits for it — unless
    /// it has waited `max_wait` (then it runs between two steps, bounding
    /// the starvation of e.g. training under constant traffic). Idle jobs
    /// run one at a time in submission order, and requests that arrive
    /// meanwhile go first.
    pub fn idle_job<B, R, F>(&self, max_wait: Option<Duration>, f: F) -> JobResult<R>
    where
        B: Backend,
        R: Send + 'static,
        F: FnOnce(&mut Engine<B>) -> R + Send + 'static,
    {
        let (tx, rx) = oneshot::channel();
        let job: Job<B> = Box::new(move |engine| {
            let _ = tx.send(f(engine));
        });
        let deadline = max_wait.map(|w| Instant::now() + w);
        let _ = self.inner.tx.send(Command::IdleJob { job: Box::new(job), deadline });
        JobResult(rx)
    }

    /// Serve `adapter` as policy `version` ([`Engine::set_adapter`]).
    pub fn set_adapter<B: Backend>(&self, adapter: Option<Arc<dyn Adapter<B>>>, version: u64) -> JobResult<Result<()>> {
        self.job(move |e: &mut Engine<B>| e.set_adapter(adapter, version))
    }
}

/// All events of a finished request.
#[derive(Clone, Debug, PartialEq)]
pub struct Completion {
    pub tokens: Vec<TokenOutput>,
    pub finish: FinishReason,
    pub usage: Usage,
}

impl Completion {
    pub fn token_ids(&self) -> Vec<u32> {
        self.tokens.iter().map(|t| t.id).collect()
    }
}

/// Events of one submitted request: tokens, then exactly one
/// [`Event::Finished`] or [`Event::Error`].
pub struct RequestStream {
    id: RequestId,
    rx: UnboundedReceiver<Event>,
    tx: Sender<Command>,
    done: bool,
}

impl RequestStream {
    pub fn id(&self) -> RequestId {
        self.id
    }

    /// The next event; `None` after the last one (or if the engine stopped).
    pub async fn recv(&mut self) -> Option<Event> {
        if self.done {
            return None;
        }
        let e = self.rx.recv().await;
        self.done = e.as_ref().is_none_or(Event::is_last);
        e
    }

    /// [`recv`](Self::recv) for synchronous callers (panics inside an async
    /// runtime).
    pub fn blocking_recv(&mut self) -> Option<Event> {
        if self.done {
            return None;
        }
        let e = self.rx.blocking_recv();
        self.done = e.as_ref().is_none_or(Event::is_last);
        e
    }

    /// Ask the engine to stop the request; a [`FinishReason::Abort`] event
    /// follows unless it already finished.
    pub fn abort(&self) {
        let _ = self.tx.send(Command::Abort(self.id));
    }

    /// Wait for the whole request.
    pub async fn collect(mut self) -> Result<Completion> {
        let mut tokens = Vec::new();
        loop {
            match Self::fold(&mut tokens, self.recv().await) {
                Some(done) => return done,
                None => continue,
            }
        }
    }

    /// [`collect`](Self::collect) for synchronous callers.
    pub fn blocking_collect(mut self) -> Result<Completion> {
        let mut tokens = Vec::new();
        loop {
            if let Some(done) = Self::fold(&mut tokens, self.blocking_recv()) {
                return done;
            }
        }
    }

    fn fold(tokens: &mut Vec<TokenOutput>, e: Option<Event>) -> Option<Result<Completion>> {
        match e {
            Some(Event::Token(t)) => {
                tokens.push(t);
                None
            }
            Some(Event::Finished { reason, usage }) => {
                Some(Ok(Completion { tokens: std::mem::take(tokens), finish: reason, usage }))
            }
            Some(Event::Error(e)) => Some(Err(e)),
            None => Some(Err(Error::invalid("engine stopped before the request finished"))),
        }
    }
}

impl Drop for RequestStream {
    fn drop(&mut self) {
        if !self.done {
            let _ = self.tx.send(Command::Abort(self.id));
        }
    }
}

fn serve<B: Backend>(mut engine: Engine<B>, rx: Receiver<Command>, stats: &Mutex<EngineStats>) {
    let mut streams: HashMap<RequestId, UnboundedSender<Event>> = HashMap::new();
    let deliver = |engine: &mut Engine<B>, streams: &mut HashMap<_, UnboundedSender<Event>>, o: Output| {
        let last = o.event.is_last();
        let Some(tx) = streams.get(&o.id) else { return };
        if tx.send(o.event).is_err() {
            streams.remove(&o.id);
            engine.abort(o.id);
        } else if last {
            streams.remove(&o.id);
        }
    };
    let mut idle: std::collections::VecDeque<(Box<dyn Any + Send>, Option<Instant>)> = Default::default();
    let run_job = |engine: &mut Engine<B>, job: Box<dyn Any + Send>| {
        // Another backend's job is dropped, which fails its JobResult.
        if let Ok(job) = job.downcast::<Job<B>>() {
            job(engine);
        }
    };
    loop {
        // Block only when idle with nothing deferred.
        let first = if engine.has_work() || !idle.is_empty() {
            match rx.try_recv() {
                Ok(c) => Some(c),
                Err(TryRecvError::Empty) => None,
                Err(TryRecvError::Disconnected) => return,
            }
        } else {
            match rx.recv() {
                Ok(c) => Some(c),
                Err(_) => return,
            }
        };
        for cmd in first.into_iter().chain(rx.try_iter()) {
            match cmd {
                Command::Submit { id, request, events } => match engine.add_request(id, request) {
                    Ok(()) => {
                        streams.insert(id, events);
                    }
                    Err(e) => {
                        let _ = events.send(Event::Error(e));
                    }
                },
                Command::Abort(id) => {
                    if let Some(o) = engine.abort(id) {
                        deliver(&mut engine, &mut streams, o);
                    }
                }
                Command::Job(job) => run_job(&mut engine, job),
                Command::IdleJob { job, deadline } => idle.push_back((job, deadline)),
                Command::Shutdown => {
                    for o in engine.abort_all() {
                        deliver(&mut engine, &mut streams, o);
                    }
                    return;
                }
            }
        }
        // One idle job per loop turn, so requests submitted while it ran are
        // admitted before the next one.
        let due = idle.front().is_some_and(|(_, d)| d.is_some_and(|d| Instant::now() >= d));
        if (!engine.has_work() || due)
            && let Some((job, _)) = idle.pop_front()
        {
            run_job(&mut engine, job);
            *stats.lock().unwrap_or_else(|p| p.into_inner()) = engine.stats();
            if !engine.has_work() {
                continue;
            }
        }
        if engine.has_work() {
            match engine.step() {
                Ok(outs) => outs.into_iter().for_each(|o| deliver(&mut engine, &mut streams, o)),
                Err(e) => {
                    let msg = format!("engine step failed: {e}");
                    for (_, tx) in streams.drain() {
                        let _ = tx.send(Event::Error(Error::invalid(&msg)));
                    }
                    engine.abort_all();
                }
            }
        }
        *stats.lock().unwrap_or_else(|p| p.into_inner()) = engine.stats();
    }
}
