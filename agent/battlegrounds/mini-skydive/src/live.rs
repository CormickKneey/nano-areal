use std::collections::{BTreeMap, VecDeque};
use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::os::unix::fs::MetadataExt;
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

use image::RgbImage;
use image::imageops::FilterType;

use crate::executor::{BoardGeometry, Command, ExecutionResult, Executor, Point, bezier_path};
use crate::game::{DecisionPoints, Game, Observation};
use crate::power_log::EventKind;
use crate::prompt::{ActionType, LegalAction, number_actions};
use crate::render::render_frame;
use crate::reward::StepOutcome;
use crate::rng::SplitMix64;
use crate::state::GameState;
use crate::{Error, Result};

pub trait LineSource: Send {
    fn poll(&mut self) -> Result<Vec<String>>;
}

#[derive(Debug)]
pub struct FileTail {
    path: PathBuf,
    offset: u64,
    inode: Option<u64>,
    partial: Vec<u8>,
}

impl FileTail {
    pub fn open(path: impl Into<PathBuf>, from_end: bool) -> Self {
        let path = path.into();
        let meta = std::fs::metadata(&path).ok();
        let offset = if from_end { meta.as_ref().map_or(0, |m| m.len()) } else { 0 };
        Self { path, offset, inode: meta.map(|m| m.ino()), partial: Vec::new() }
    }

    pub fn path(&self) -> &Path {
        &self.path
    }
}

impl LineSource for FileTail {
    fn poll(&mut self) -> Result<Vec<String>> {
        let Ok(mut f) = File::open(&self.path) else { return Ok(Vec::new()) };
        let meta = f.metadata()?;
        if meta.len() < self.offset || self.inode.is_some_and(|i| i != meta.ino()) {
            self.offset = 0;
            self.partial.clear();
        }
        self.inode = Some(meta.ino());
        if meta.len() == self.offset {
            return Ok(Vec::new());
        }
        f.seek(SeekFrom::Start(self.offset))?;
        let mut buf = Vec::new();
        f.take(meta.len() - self.offset).read_to_end(&mut buf)?;
        self.offset += buf.len() as u64;
        self.partial.extend_from_slice(&buf);
        let Some(last) = self.partial.iter().rposition(|&b| b == b'\n') else { return Ok(Vec::new()) };
        let rest = self.partial.split_off(last + 1);
        let done = std::mem::replace(&mut self.partial, rest);
        Ok(done[..last]
            .split(|&b| b == b'\n')
            .map(|l| String::from_utf8_lossy(l.strip_suffix(b"\r").unwrap_or(l)).into_owned())
            .collect())
    }
}

#[derive(Clone, Debug, Default)]
pub struct ScriptedLines {
    bursts: VecDeque<Vec<String>>,
    silent: bool,
}

impl ScriptedLines {
    pub fn new(bursts: impl IntoIterator<Item = Vec<String>>) -> Self {
        Self { bursts: bursts.into_iter().collect(), silent: false }
    }
}

impl LineSource for ScriptedLines {
    fn poll(&mut self) -> Result<Vec<String>> {
        if std::mem::replace(&mut self.silent, true) {
            self.silent = false;
            return Ok(Vec::new());
        }
        Ok(self.bursts.pop_front().unwrap_or_default())
    }
}

pub trait FrameSource: Send {
    fn capture(&mut self, state: &GameState) -> Result<Option<RgbImage>>;
}

#[derive(Clone, Copy, Debug, Default)]
pub struct NoFrames;

impl FrameSource for NoFrames {
    fn capture(&mut self, _: &GameState) -> Result<Option<RgbImage>> {
        Ok(None)
    }
}

#[derive(Clone, Copy, Debug)]
pub struct RenderedFrames(pub u32, pub u32);

impl FrameSource for RenderedFrames {
    fn capture(&mut self, state: &GameState) -> Result<Option<RgbImage>> {
        Ok(Some(render_frame(state, self.0, self.1)))
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Region {
    pub x: f64,
    pub y: f64,
    pub width: f64,
    pub height: f64,
}

impl Region {
    pub fn geometry(&self) -> BoardGeometry {
        BoardGeometry::new(self.width, self.height, self.x, self.y)
    }
}

impl std::str::FromStr for Region {
    type Err = String;
    fn from_str(s: &str) -> std::result::Result<Self, String> {
        let v: Vec<f64> = s
            .split(',')
            .map(|p| p.trim().parse::<f64>())
            .collect::<std::result::Result<_, _>>()
            .map_err(|e| format!("region {s:?}: {e}"))?;
        match v[..] {
            [x, y, width, height] if width > 0.0 && height > 0.0 => Ok(Self { x, y, width, height }),
            _ => Err(format!("region {s:?}: expected x,y,width,height")),
        }
    }
}

#[derive(Clone, Debug)]
pub struct ScreenCapture {
    pub region: Option<Region>,
    pub fit: (u32, u32),
    path: PathBuf,
}

impl ScreenCapture {
    pub fn new(region: Option<Region>, fit: (u32, u32)) -> Self {
        let path = std::env::temp_dir().join(format!("mini-skydive-frame-{}.png", std::process::id()));
        Self { region, fit, path }
    }
}

impl FrameSource for ScreenCapture {
    fn capture(&mut self, _: &GameState) -> Result<Option<RgbImage>> {
        let mut cmd = std::process::Command::new("/usr/sbin/screencapture");
        cmd.args(["-x", "-t", "png"]);
        if let Some(r) = self.region {
            cmd.arg(format!("-R{},{},{},{}", r.x, r.y, r.width, r.height));
        }
        let status = cmd.arg(&self.path).status()?;
        if !status.success() {
            return Err(Error::Capture(format!("screencapture exited with {status}")));
        }
        let img = image::open(&self.path).map_err(|e| Error::Capture(e.to_string()))?.to_rgb8();
        let (w, h) = img.dimensions();
        let scale = (self.fit.0 as f64 / w as f64).min(self.fit.1 as f64 / h as f64).min(1.0);
        if scale >= 1.0 {
            return Ok(Some(img));
        }
        let (nw, nh) = (((w as f64 * scale) as u32).max(1), ((h as f64 * scale) as u32).max(1));
        Ok(Some(image::imageops::resize(&img, nw, nh, FilterType::Triangle)))
    }
}

#[derive(Clone, Debug)]
pub struct LiveConfig {
    pub poll: Duration,
    pub quiet: Duration,
    pub redecide: Duration,
    pub deadman: Duration,
    pub start_timeout: Duration,
    pub max_steps_per_turn: usize,
}

impl Default for LiveConfig {
    fn default() -> Self {
        Self {
            poll: Duration::from_millis(50),
            quiet: Duration::from_millis(250),
            redecide: Duration::from_secs(8),
            deadman: Duration::from_secs(180),
            start_timeout: Duration::from_secs(900),
            max_steps_per_turn: 12,
        }
    }
}

pub struct LiveGame {
    source: Box<dyn LineSource>,
    frames: Box<dyn FrameSource>,
    executor: Box<dyn Executor>,
    config: LiveConfig,
    points: DecisionPoints,
    pending: Option<Observation>,
    started: bool,
    over: bool,
    abandoned: bool,
    created: Instant,
    last_line: Instant,
    last_act: Option<Instant>,
    steps: usize,
    turn: u32,
    steps_this_turn: usize,
    last_step_turn: Option<u32>,
    combat: BTreeMap<u32, i32>,
}

impl LiveGame {
    pub fn new(
        source: Box<dyn LineSource>,
        frames: Box<dyn FrameSource>,
        executor: Box<dyn Executor>,
        config: LiveConfig,
        local_player_name: Option<&str>,
    ) -> Self {
        let now = Instant::now();
        Self {
            source,
            frames,
            executor,
            config,
            points: DecisionPoints::new(local_player_name),
            pending: None,
            started: false,
            over: false,
            abandoned: false,
            created: now,
            last_line: now,
            last_act: None,
            steps: 0,
            turn: 0,
            steps_this_turn: 0,
            last_step_turn: None,
            combat: BTreeMap::new(),
        }
    }

    pub fn abandoned(&self) -> bool {
        self.abandoned
    }

    pub fn executor(&self) -> &dyn Executor {
        self.executor.as_ref()
    }

    pub fn state(&self) -> GameState {
        self.points.parser().state()
    }

    fn feed(&mut self, line: &str) {
        for e in self.points.feed(line) {
            match e.kind {
                EventKind::GameStarted { .. } => self.started = true,
                EventKind::CombatEnded { combat_hp_delta, .. } => {
                    *self.combat.entry(self.last_step_turn.unwrap_or(e.turn)).or_default() += combat_hp_delta;
                }
                _ => {}
            }
        }
        if self.points.game_over() {
            self.over = true;
        }
    }

    fn observation(&mut self, state: GameState, mut actions: Vec<LegalAction>) -> Result<Observation> {
        if state.turn != self.turn {
            self.turn = state.turn;
            self.steps_this_turn = 0;
        }
        if self.steps_this_turn >= self.config.max_steps_per_turn
            && actions.iter().any(|a| a.action_type == ActionType::EndTurn)
        {
            actions.retain(|a| a.action_type == ActionType::EndTurn);
            actions = number_actions(actions.into_iter().map(|a| (a.action_type, a.label, a.params)).collect());
        }
        let frame = self.frames.capture(&state)?;
        Ok(Observation { state, actions, frame })
    }
}

impl Game for LiveGame {
    fn observe(&mut self) -> Result<Option<Observation>> {
        if let Some(obs) = &self.pending {
            return Ok(Some(obs.clone()));
        }
        loop {
            if self.over {
                return Ok(None);
            }
            let lines = self.source.poll()?;
            let now = Instant::now();
            if !lines.is_empty() {
                self.last_line = now;
                for line in &lines {
                    self.feed(line);
                    if self.over {
                        return Ok(None);
                    }
                }
                continue;
            }
            if now.duration_since(self.last_line) >= self.config.quiet {
                if let Some((state, actions)) = self.points.check(false) {
                    self.started = true;
                    let obs = self.observation(state, actions)?;
                    self.last_act = None;
                    self.pending = Some(obs.clone());
                    return Ok(Some(obs));
                }
                if self.last_act.is_some_and(|t| now.duration_since(t) >= self.config.redecide) {
                    self.last_act = None;
                    self.points.forget();
                    continue;
                }
            }
            if self.started && now.duration_since(self.last_line) >= self.config.deadman {
                self.over = true;
                self.abandoned = true;
                return Ok(None);
            }
            if !self.started && now.duration_since(self.created) >= self.config.start_timeout {
                return Err(Error::Capture(format!("no match started within {:?}", self.config.start_timeout)));
            }
            std::thread::sleep(self.config.poll);
        }
    }

    fn act(&mut self, action: &LegalAction) -> Result<StepOutcome> {
        let obs = self.pending.take().ok_or(Error::GameOver)?;
        let r = self.executor.execute_action(action, &obs.state)?;
        if r.interrupted {
            return Err(Error::Executor("interrupted: the pointer moved during execution".into()));
        }
        if !r.ok {
            return Err(Error::Executor(r.error.unwrap_or_else(|| "failed".into())));
        }
        let state = &obs.state;
        let outcome = StepOutcome {
            response_id: format!("{}:{}", state.game_id, self.steps),
            turn: state.turn,
            step_idx: self.steps,
            action_type: action.action_type.as_str().into(),
            unspent_gold_at_end_turn: if action.action_type == ActionType::EndTurn { state.gold } else { 0 },
            ..StepOutcome::default()
        };
        self.steps += 1;
        self.steps_this_turn = if action.action_type == ActionType::EndTurn { 0 } else { self.steps_this_turn + 1 };
        self.last_step_turn = Some(state.turn);
        self.last_act = Some(Instant::now());
        Ok(outcome)
    }

    fn placement(&self) -> Option<u8> {
        self.points.parser().state().placement
    }

    fn combat_deltas(&self) -> BTreeMap<u32, i32> {
        self.combat.clone()
    }
}

pub fn discover_power_log(dir: Option<&Path>) -> Option<PathBuf> {
    let home = std::env::var_os("HOME").map(PathBuf::from).unwrap_or_default();
    let dirs: Vec<PathBuf> = match dir {
        Some(d) if d.is_file() => return Some(d.to_path_buf()),
        Some(d) => vec![d.to_path_buf()],
        None => vec![home.join("Library/Logs/Hearthstone"), PathBuf::from("/Applications/Hearthstone/Logs")],
    };
    let mut found: Vec<(std::time::SystemTime, PathBuf)> = Vec::new();
    for d in dirs {
        let mut candidates = vec![d.join("Power.log")];
        if let Ok(entries) = std::fs::read_dir(&d) {
            candidates.extend(entries.filter_map(|e| e.ok()).map(|e| e.path().join("Power.log")));
        }
        for p in candidates {
            if let Ok(t) = std::fs::metadata(&p).and_then(|m| m.modified()) {
                found.push((t, p));
            }
        }
    }
    found.sort();
    found.pop().map(|(_, p)| p)
}

#[cfg(target_os = "macos")]
mod cg {
    use std::ffi::c_void;

    #[repr(C)]
    #[derive(Clone, Copy, Debug, Default)]
    pub struct CGPoint {
        pub x: f64,
        pub y: f64,
    }

    #[repr(C)]
    #[derive(Clone, Copy, Debug, Default)]
    pub struct CGSize {
        pub width: f64,
        pub height: f64,
    }

    #[repr(C)]
    #[derive(Clone, Copy, Debug, Default)]
    pub struct CGRect {
        pub origin: CGPoint,
        pub size: CGSize,
    }

    pub const LEFT_DOWN: u32 = 1;
    pub const LEFT_UP: u32 = 2;
    pub const MOVED: u32 = 5;
    pub const LEFT_DRAGGED: u32 = 6;
    const HID_TAP: u32 = 0;
    const LEFT_BUTTON: u32 = 0;

    #[link(name = "CoreGraphics", kind = "framework")]
    unsafe extern "C" {
        fn CGEventCreateMouseEvent(source: *const c_void, kind: u32, at: CGPoint, button: u32) -> *mut c_void;
        fn CGEventCreate(source: *const c_void) -> *mut c_void;
        fn CGEventGetLocation(event: *const c_void) -> CGPoint;
        fn CGEventPost(tap: u32, event: *mut c_void);
        fn CGMainDisplayID() -> u32;
        fn CGDisplayBounds(display: u32) -> CGRect;
        fn CGPreflightPostEventAccess() -> bool;
        fn CGPreflightScreenCaptureAccess() -> bool;
    }

    #[link(name = "CoreFoundation", kind = "framework")]
    unsafe extern "C" {
        fn CFRelease(cf: *const c_void);
    }

    pub fn post(kind: u32, at: CGPoint) -> bool {
        unsafe {
            let e = CGEventCreateMouseEvent(std::ptr::null(), kind, at, LEFT_BUTTON);
            if e.is_null() {
                return false;
            }
            CGEventPost(HID_TAP, e);
            CFRelease(e);
        }
        true
    }

    pub fn location() -> Option<CGPoint> {
        unsafe {
            let e = CGEventCreate(std::ptr::null());
            if e.is_null() {
                return None;
            }
            let p = CGEventGetLocation(e);
            CFRelease(e);
            Some(p)
        }
    }

    pub fn main_display() -> CGRect {
        unsafe { CGDisplayBounds(CGMainDisplayID()) }
    }

    pub fn permissions() -> (bool, bool) {
        unsafe { (CGPreflightPostEventAccess(), CGPreflightScreenCaptureAccess()) }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct Preflight {
    pub post_events: bool,
    pub screen_capture: bool,
    pub display: Region,
}

#[cfg(target_os = "macos")]
pub fn preflight() -> Preflight {
    let (post_events, screen_capture) = cg::permissions();
    let r = cg::main_display();
    let display = Region { x: r.origin.x, y: r.origin.y, width: r.size.width, height: r.size.height };
    Preflight { post_events, screen_capture, display }
}

#[cfg(target_os = "macos")]
#[derive(Debug)]
pub struct CgEventExecutor {
    geometry: BoardGeometry,
    rng: SplitMix64,
    pub interrupt_px: f64,
    pub click_hold: Duration,
    last: Option<Point>,
}

#[cfg(target_os = "macos")]
impl CgEventExecutor {
    pub fn new(geometry: BoardGeometry, seed: u64) -> Self {
        Self {
            geometry,
            rng: SplitMix64::new(seed),
            interrupt_px: 24.0,
            click_hold: Duration::from_millis(40),
            last: None,
        }
    }

    fn moved_by_user(&self) -> bool {
        match (self.last, cg::location()) {
            (Some(p), Some(now)) => (now.x - p.x).hypot(now.y - p.y) > self.interrupt_px,
            _ => false,
        }
    }

    fn post(&mut self, kind: u32, p: Point) -> Result<()> {
        if !cg::post(kind, cg::CGPoint { x: p.x, y: p.y }) {
            return Err(Error::Executor("CGEventCreateMouseEvent failed".into()));
        }
        self.last = Some(p);
        Ok(())
    }
}

#[cfg(target_os = "macos")]
impl Executor for CgEventExecutor {
    fn geometry(&self) -> &BoardGeometry {
        &self.geometry
    }

    fn execute(&mut self, commands: &[Command]) -> Result<ExecutionResult> {
        let t0 = Instant::now();
        if commands.is_empty() {
            return Err(Error::Executor("empty command batch".into()));
        }
        let mut interrupted = false;
        for c in commands {
            if self.moved_by_user() {
                interrupted = true;
                break;
            }
            match c {
                Command::Click { at, .. } => {
                    self.post(cg::MOVED, *at)?;
                    std::thread::sleep(Duration::from_millis(30));
                    self.post(cg::LEFT_DOWN, *at)?;
                    std::thread::sleep(self.click_hold);
                    self.post(cg::LEFT_UP, *at)?;
                }
                Command::Drag { from, to, duration_ms, .. } => {
                    self.post(cg::MOVED, *from)?;
                    std::thread::sleep(Duration::from_millis(30));
                    self.post(cg::LEFT_DOWN, *from)?;
                    let path = bezier_path(*from, *to, 24, Some(&mut self.rng));
                    let dt = Duration::from_millis(u64::from(*duration_ms) / path.len().max(1) as u64);
                    for p in path {
                        std::thread::sleep(dt);
                        self.post(cg::LEFT_DRAGGED, p)?;
                    }
                    self.post(cg::LEFT_UP, *to)?;
                }
                Command::Wait { ms } => std::thread::sleep(Duration::from_millis(u64::from(*ms))),
            }
            std::thread::sleep(Duration::from_millis(60));
        }
        Ok(ExecutionResult {
            ok: !interrupted,
            mode: "cg_event".into(),
            latency_ms: t0.elapsed().as_secs_f64() * 1e3,
            commands: commands.to_vec(),
            error: interrupted.then(|| "interrupted by the user".into()),
            interrupted,
        })
    }
}
