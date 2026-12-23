//! The AV-QA task families, their rendering into engine prompts, and a
//! per-family evaluator.

use std::collections::BTreeMap;
use std::fmt;
use std::str::FromStr;
use std::sync::Arc;
use std::time::Instant;

use archon_core::{Audio, Error, Media, Result, Video};
use archon_engine::{EngineHandle, MediaItem};
use archon_models::Processor;
use archon_rl::{
    BoxFuture, ChoiceMatch, Eval, Evaluator, Reward, Scored, SingleTurnEval, Task, Tasks, answer_tag, choice_letter,
};
use archon_tokenizer::RenderOptions;
use serde::Serialize;
use serde_json::{Value, json};

use crate::synth::{Rng, SAMPLE_RATE, Track, solid_frame};

/// Test tasks use seeds from here (train seeds count from 0).
pub const TEST_SEED: u64 = 1_000_000;

const LETTERS: [char; 4] = ['A', 'B', 'C', 'D'];

/// `sync` colors (names as the options spell them).
pub const PALETTE: [(&str, [u8; 3]); 6] = [
    ("red", [215, 40, 40]),
    ("green", [40, 165, 60]),
    ("blue", [40, 80, 215]),
    ("yellow", [235, 205, 40]),
    ("purple", [135, 55, 175]),
    ("orange", [240, 135, 30]),
];

#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize)]
#[serde(rename_all = "lowercase")]
pub enum Kind {
    /// How many beeps: audio.
    Count,
    /// Which tone is highest: audio.
    Pitch,
    /// Which color is on screen at the beep: video with its soundtrack.
    Sync,
}

impl Kind {
    pub const ALL: [Kind; 3] = [Kind::Count, Kind::Pitch, Kind::Sync];

    pub fn name(self) -> &'static str {
        match self {
            Kind::Count => "count",
            Kind::Pitch => "pitch",
            Kind::Sync => "sync",
        }
    }

    fn salt(self) -> u64 {
        match self {
            Kind::Count => 0xC0_0417,
            Kind::Pitch => 0x91_7C4E,
            Kind::Sync => 0x5E_1C0D,
        }
    }
}

impl fmt::Display for Kind {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.name())
    }
}

impl FromStr for Kind {
    type Err = Error;
    fn from_str(s: &str) -> Result<Self> {
        Kind::ALL
            .into_iter()
            .find(|k| k.name() == s)
            .ok_or_else(|| Error::invalid(format!("unknown task kind {s:?} (count, pitch, sync)")))
    }
}

/// Signal parameters (defaults are what the real runs use).
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct SynthConfig {
    /// Seconds per color segment of a `sync` video; the default matches
    /// Qwen2.5-Omni's 2 s TMRoPE chunks, so each color is one chunk.
    pub segment_seconds: f64,
    /// Frame rate of `sync` videos (at the processor's 2 fps every frame is
    /// kept and one temporal patch spans 1 s).
    pub fps: f64,
    /// `sync` frame size `(width, height)`. 448x224 is exactly the Omni
    /// video minimum: 128 tokens per temporal patch.
    pub frame: (usize, usize),
    /// Background noise amplitude.
    pub noise: f32,
}

impl Default for SynthConfig {
    fn default() -> Self {
        Self { segment_seconds: 2.0, fps: 2.0, frame: (448, 224), noise: 0.02 }
    }
}

/// Describe-then-answer: Qwen2.5-Omni-3B formats 81% of greedy answers this
/// way (6% with only the answer request) and the description is where it
/// grounds the choice in what it heard and saw.
pub const DEFAULT_INSTRUCTION: &str =
    "First describe what you hear and see, then answer with the option's letter in <answer> </answer> tags.";

/// How a task becomes a chat prompt.
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct PromptStyle {
    /// A system message (`None`: the template's default).
    pub system: Option<String>,
    /// Appended after the options.
    pub instruction: String,
}

impl Default for PromptStyle {
    fn default() -> Self {
        Self { system: None, instruction: DEFAULT_INSTRUCTION.into() }
    }
}

/// One generated question: a clip, four options and the correct letter.
#[derive(Clone, Debug, PartialEq)]
pub struct AvQa {
    pub id: String,
    pub kind: Kind,
    pub seed: u64,
    pub question: String,
    pub options: Vec<String>,
    pub answer: char,
    /// `Media::Audio`, or `Media::Video` with its soundtrack.
    pub media: Media,
}

impl AvQa {
    pub fn generate(kind: Kind, seed: u64, cfg: &SynthConfig) -> Result<Self> {
        let mut rng = Rng::new(seed ^ kind.salt().wrapping_mul(0x9E37_79B9_7F4A_7C15));
        let (question, correct, distractors, media) = match kind {
            Kind::Count => count(&mut rng, cfg)?,
            Kind::Pitch => pitch(&mut rng, cfg)?,
            Kind::Sync => sync(&mut rng, cfg)?,
        };
        let mut options = distractors;
        options.push(correct.clone());
        rng.shuffle(&mut options);
        let at = options.iter().position(|o| *o == correct).expect("correct option present");
        Ok(Self {
            id: format!("{kind}-{seed}"),
            kind,
            seed,
            question: question.into(),
            options,
            answer: LETTERS[at],
            media,
        })
    }

    /// The same question with its options rotated left by `k`: option `i`
    /// moves to letter `(i - k) mod 4`, so rotations `0..4` put the correct
    /// option under every letter once.
    pub fn rotated(&self, k: usize) -> Self {
        let mut qa = self.clone();
        let n = qa.options.len();
        qa.options.rotate_left(k % n);
        let at = (LETTERS.iter().position(|&l| l == self.answer).expect("answer is a letter") + n - k % n) % n;
        qa.answer = LETTERS[at];
        qa
    }

    /// The clip's audio (a video's soundtrack).
    pub fn audio(&self) -> Option<&Audio> {
        match &self.media {
            Media::Audio(a) => Some(a),
            Media::Video(v) => v.audio.as_ref(),
            _ => None,
        }
    }

    pub fn seconds(&self) -> f64 {
        self.audio().map_or(0.0, Audio::seconds)
    }

    pub fn text(&self, instruction: &str) -> String {
        let mut s = self.question.clone();
        for (l, o) in LETTERS.iter().zip(&self.options) {
            s.push_str(&format!("\n{l}. {o}"));
        }
        if !instruction.is_empty() {
            s.push('\n');
            s.push_str(instruction);
        }
        s
    }

    pub fn messages(&self, style: &PromptStyle) -> Value {
        let part = match self.media {
            Media::Video(_) => json!({"type": "video"}),
            _ => json!({"type": "audio"}),
        };
        let user = json!({"role": "user", "content": [part, {"type": "text", "text": self.text(&style.instruction)}]});
        match &style.system {
            Some(s) => json!([{"role": "system", "content": s}, user]),
            None => json!([user]),
        }
    }
}

type Parts = (&'static str, String, Vec<String>, Media);

fn audio_of(track: Track) -> Result<Audio> {
    Audio::new(track.samples, SAMPLE_RATE)
}

/// 1–5 beeps of one pitch (0.15–0.25 s, gaps 0.25–0.5 s) in noise.
fn count(rng: &mut Rng, cfg: &SynthConfig) -> Result<Parts> {
    let n = 1 + rng.below(5);
    let freq = rng.range(600.0, 1200.0);
    let mut t = rng.range(0.2, 0.5);
    let mut beeps = Vec::with_capacity(n);
    for j in 0..n {
        let d = rng.range(0.15, 0.25);
        beeps.push((t, d));
        t += d + if j + 1 < n { rng.range(0.25, 0.5) } else { 0.0 };
    }
    let mut track = Track::silence(t + 0.3);
    for (s, d) in beeps {
        track.add_tone(s, d, freq, 0.5);
    }
    track.add_noise(cfg.noise, rng);
    let mut others: Vec<usize> = (1..=6).filter(|&k| k != n).collect();
    rng.shuffle(&mut others);
    let distractors = others[..3].iter().map(|k| k.to_string()).collect();
    Ok(("How many beeps are there in the audio?", n.to_string(), distractors, Media::Audio(audio_of(track)?)))
}

/// Three 0.4 s tones 0.3 s apart; distinct pitches are at least four
/// semitones apart, and one clip in six repeats a single pitch.
fn pitch(rng: &mut Rng, cfg: &SynthConfig) -> Result<Parts> {
    const OPTIONS: [&str; 4] = ["the first tone", "the second tone", "the third tone", "all three are the same"];
    let freqs: Vec<f64> = if rng.below(6) == 0 {
        vec![rng.range(300.0, 900.0); 3]
    } else {
        let base = rng.range(250.0, 450.0);
        let a = 4.0 + rng.below(5) as f64;
        let b = 4.0 + rng.below(5) as f64;
        let mut f: Vec<f64> = [0.0, a, a + b].iter().map(|st| base * 2f64.powf(st / 12.0)).collect();
        rng.shuffle(&mut f);
        f
    };
    let lead = 0.3;
    let mut track = Track::silence(lead + 3.0 * 0.4 + 2.0 * 0.3 + 0.3);
    for (i, &f) in freqs.iter().enumerate() {
        track.add_tone(lead + i as f64 * 0.7, 0.4, f, 0.4);
    }
    track.add_noise(cfg.noise, rng);
    let same = freqs.iter().all(|&f| f == freqs[0]);
    let hi = if same { 3 } else { (0..3).max_by(|&i, &j| freqs[i].total_cmp(&freqs[j])).expect("three tones") };
    let distractors = (0..4).filter(|&i| i != hi).map(|i| OPTIONS[i].to_string()).collect();
    Ok((
        "You will hear three tones, one after another. Which tone has the highest pitch?",
        OPTIONS[hi].to_string(),
        distractors,
        Media::Audio(audio_of(track)?),
    ))
}

/// Three solid colors, one per segment, and a single 0.3 s beep inside one
/// segment (clear of its edges); a fourth color is a distractor.
fn sync(rng: &mut Rng, cfg: &SynthConfig) -> Result<Parts> {
    let mut colors: Vec<usize> = (0..PALETTE.len()).collect();
    rng.shuffle(&mut colors);
    let seg = cfg.segment_seconds;
    let k = rng.below(3);
    let beep = 0.3f64.min(seg / 3.0);
    let at = k as f64 * seg + rng.range(seg * 0.15, seg * 0.85 - beep);
    let mut track = Track::silence(3.0 * seg);
    track.add_tone(at, beep, rng.range(800.0, 1200.0), 0.6);
    track.add_noise(cfg.noise, rng);
    let per = (seg * cfg.fps).round().max(1.0) as usize;
    let (w, h) = cfg.frame;
    let frames = colors[..3].iter().flat_map(|&c| std::iter::repeat_n(solid_frame(w, h, PALETTE[c].1), per)).collect();
    let video = Video::new(frames, cfg.fps)?.with_audio(audio_of(track)?);
    let distractors = [colors[(k + 1) % 3], colors[(k + 2) % 3], colors[3]].map(|c| PALETTE[c].0.to_string()).into();
    Ok((
        "The screen shows three colors in turn while a single beep sounds. What color fills the screen when the beep sounds?",
        PALETTE[colors[k]].0.to_string(),
        distractors,
        Media::Video(video),
    ))
}

/// Task `i` is kind `kinds[i % kinds.len()]` with seed `base_seed + i`,
/// generated and rendered with the checkpoint's processor on demand.
pub struct AvQaTasks {
    pub processor: Arc<Processor>,
    pub kinds: Vec<Kind>,
    pub base_seed: u64,
    pub len: usize,
    pub synth: SynthConfig,
    pub style: PromptStyle,
    /// Advantage groups see the options rotated (sample `j` by `j mod 4`),
    /// so each letter is correct equally often within a group of 4 and the
    /// advantages of always answering one letter sum to zero. Off: every
    /// sample of a group sees the same order.
    pub rotate_groups: bool,
}

impl AvQaTasks {
    pub fn qa(&self, i: usize) -> Result<AvQa> {
        if self.kinds.is_empty() {
            return Err(Error::invalid("AvQaTasks without kinds"));
        }
        AvQa::generate(self.kinds[i % self.kinds.len()], self.base_seed + i as u64, &self.synth)
    }

    pub fn render(&self, qa: &AvQa) -> Result<Task> {
        let opts = RenderOptions { add_generation_prompt: true, ..RenderOptions::default() };
        let p = self.processor.prepare(&qa.messages(&self.style), &opts, std::slice::from_ref(&qa.media))?;
        Ok(Task {
            id: qa.id.clone(),
            prompt: p.ids,
            media: p.media.into_iter().map(|m| MediaItem::new(m.input)).collect(),
            answer: qa.answer.to_string(),
        })
    }
}

impl Tasks for AvQaTasks {
    fn len(&self) -> usize {
        self.len
    }

    fn get(&self, i: usize) -> Result<Task> {
        if i >= self.len {
            return Err(Error::invalid(format!("no task {i}")));
        }
        self.render(&self.qa(i)?)
    }

    fn group(&self, i: usize, n: usize) -> Result<Vec<Task>> {
        if !self.rotate_groups || n == 0 {
            return Ok(vec![self.get(i)?; n]);
        }
        if i >= self.len {
            return Err(Error::invalid(format!("no task {i}")));
        }
        let qa = self.qa(i)?;
        let mut rendered =
            (0..n.min(LETTERS.len())).map(|k| self.render(&qa.rotated(k))).collect::<Result<Vec<_>>>()?;
        // The media are the same clip: keep one prepared copy.
        let media = rendered[0].media.clone();
        for t in &mut rendered[1..] {
            if t.media.iter().map(|m| m.hash).ne(media.iter().map(|m| m.hash)) {
                return Err(Error::invalid(format!("{}: rotations prepared different media", qa.id)));
            }
            t.media = media.clone();
        }
        Ok((0..n).map(|j| rendered[j % rendered.len()].clone()).collect())
    }
}

/// [`ChoiceMatch`] plus `pick_<letter>` (1 for the letter a formatted answer
/// picked): their means show a collapse onto one position.
#[derive(Clone, Copy, Debug, Default)]
pub struct ChoiceWithPicks;

impl Reward for ChoiceWithPicks {
    fn score(&self, answer: &str, completion: &str) -> Scored {
        let mut s = ChoiceMatch.score(answer, completion);
        let picked = answer_tag(completion).and_then(choice_letter);
        for l in LETTERS {
            s.info.insert(format!("pick_{l}"), f64::from(u8::from(picked == Some(l))));
        }
        s
    }
}

/// One [`SingleTurnEval`] per family, run together; the merged report has
/// the overall means and `<kind>/<key>` per family (e.g. `sync/correct`).
pub struct PerKindEval {
    pub evals: Vec<(Kind, SingleTurnEval)>,
}

impl Evaluator for PerKindEval {
    fn evaluate<'a>(&'a self, engine: &'a EngineHandle) -> BoxFuture<'a, Result<Eval>> {
        Box::pin(async move {
            let t0 = Instant::now();
            let parts = futures_util::future::try_join_all(self.evals.iter().map(|(_, e)| e.evaluate(engine))).await?;
            let kinds = self.evals.iter().map(|(k, _)| *k);
            Ok(merge(kinds.zip(parts).collect(), t0.elapsed().as_secs_f64()))
        })
    }
}

/// Size-weighted overall means plus per-family `<kind>/<key>` entries.
pub fn merge(parts: Vec<(Kind, Eval)>, seconds: f64) -> Eval {
    let n: usize = parts.iter().map(|(_, e)| e.n).sum();
    let w = |e: &Eval| e.n as f64 / n.max(1) as f64;
    let mut info: BTreeMap<String, f64> = BTreeMap::new();
    for (k, e) in &parts {
        for (key, v) in &e.info {
            *info.entry(key.clone()).or_default() += v * w(e);
            info.insert(format!("{k}/{key}"), *v);
        }
    }
    Eval {
        version: parts.iter().map(|(_, e)| e.version).max().unwrap_or(0),
        n,
        reward: parts.iter().map(|(_, e)| e.reward * w(e)).sum(),
        info,
        seconds,
        examples: parts.into_iter().flat_map(|(_, e)| e.examples).collect(),
    }
}
