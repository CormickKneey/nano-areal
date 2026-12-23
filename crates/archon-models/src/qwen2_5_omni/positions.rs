//! Host-side index math for Qwen2.5-Omni (no tensors): the TMRoPE sequence
//! layout (HF `Qwen2_5OmniPreTrainedModelForConditionalGeneration.get_rope_index`),
//! contiguous M-RoPE angles, the vision window permutation
//! (`transformers.vision_utils.get_vision_window_index`) and the
//! interleave chunking (`get_chunked_index`).

use archon_core::{Error, MediaMeta, MediaSpan, Modality, Result, SequenceLayout};

use super::config::{Config, audio_tokens};

pub use crate::qwen3_vl::positions::{inv_freq, vision_rope_angles};

/// Contiguous M-RoPE angles `(L, head_dim/2)`: frequency `j` uses the t axis
/// for `j < s_t`, the h axis for `j < s_t + s_h` and the w axis otherwise
/// (HF `recomposition_frequencies`: `split(mrope_section)`, chunk `i` from
/// axis `i % 3`). Unlike Qwen3-VL the sections are not interleaved.
pub fn mrope_angles(positions: &[[i32; 3]], inv_freq: &[f32], section: [usize; 3]) -> Vec<f32> {
    let axis_of: Vec<usize> = (0..inv_freq.len())
        .map(|j| {
            if j < section[0] {
                0
            } else if j < section[0] + section[1] {
                1
            } else {
                2
            }
        })
        .collect();
    positions.iter().flat_map(|p| inv_freq.iter().zip(&axis_of).map(move |(f, &a)| p[a] as f32 * f)).collect()
}

/// Window attention order of one vision item (HF `get_vision_window_index`):
/// merged-token indices (`t * gh * gw` of them, `gh = h / merge`) visited
/// frame by frame, window by window (`vmws x vmws` merged tokens, the last
/// row/column of windows clipped), plus the merged-token count of each
/// non-empty window.
pub fn window_index(grid: [usize; 3], merge: usize, vmws: usize) -> (Vec<usize>, Vec<usize>) {
    let [t, h, w] = grid;
    let (gh, gw) = (h / merge, w / merge);
    // HF pads by `vmws - g % vmws`: a whole empty window when divisible.
    let (nh, nw) = ((gh + vmws - gh % vmws) / vmws, (gw + vmws - gw % vmws) / vmws);
    let mut index = Vec::with_capacity(t * gh * gw);
    let mut sizes = Vec::new();
    for ti in 0..t {
        for wr in 0..nh {
            for wc in 0..nw {
                let before = index.len();
                for r in wr * vmws..((wr + 1) * vmws).min(gh) {
                    for c in wc * vmws..((wc + 1) * vmws).min(gw) {
                        index.push(ti * gh * gw + r * gw + c);
                    }
                }
                if index.len() > before {
                    sizes.push(index.len() - before);
                }
            }
        }
    }
    (index, sizes)
}

/// HF `get_chunked_index`: `(start, end)` slices of `values` (relative
/// temporal positions, non-decreasing) where a new slice starts each time a
/// value reaches the next multiple of `per_chunk` (at most one boundary per
/// element, exactly like the HF loop).
pub fn chunk_bounds(values: &[i64], per_chunk: i64) -> Vec<(usize, usize)> {
    let (mut out, mut start, mut chunk) = (Vec::new(), 0, 1);
    for (i, &v) in values.iter().enumerate() {
        if v >= chunk * per_chunk {
            out.push((start, i));
            start = i;
            chunk += 1;
        }
    }
    out.push((start, values.len()));
    out
}

/// Placeholder chunks of a video interleaved with its soundtrack
/// (`use_audio_in_video`): `(start, end)` row ranges of each item, cut where
/// the temporal position reaches the next multiple of `tokens_per_chunk`
/// (`position_id_per_seconds * seconds_per_chunk`). Video chunk `j` is
/// followed by audio chunk `j`.
pub fn interleave_chunks(cfg: &Config, video: &MediaMeta, audio: &MediaMeta) -> [Vec<(usize, usize)>; 2] {
    [video, audio].map(|m| {
        let t: Vec<i64> = media_positions(cfg, m).iter().map(|p| p[0]).collect();
        chunk_bounds(&t, cfg.tokens_per_chunk())
    })
}

#[derive(Copy, Clone, PartialEq, Eq, Debug)]
enum Kind {
    Text,
    Image,
    Video,
    Audio,
}

impl Kind {
    fn modality(self) -> Modality {
        match self {
            Kind::Text => Modality::Text,
            Kind::Image => Modality::Image,
            Kind::Video => Modality::Video,
            Kind::Audio => Modality::Audio,
        }
    }
}

/// One media item's TMRoPE positions relative to its start `st` (temporal
/// values for chunking + `[t, h, w]` offsets), in placeholder order.
fn media_positions(cfg: &Config, meta: &MediaMeta) -> Vec<[i64; 3]> {
    let m = cfg.vision.spatial_merge_size;
    let [t, h, w] = meta.grid;
    match meta.modality {
        Modality::Audio => (0..audio_tokens(t) as i64).map(|k| [k; 3]).collect(),
        modality => {
            let pps = cfg.position_id_per_seconds;
            let t_index = |ti: usize| -> i64 {
                if modality == Modality::Image {
                    // `arange(t) * 1 * position_id_per_seconds` in integers.
                    ti as i64 * pps as i64
                } else {
                    // `(arange(t) * second_per_grid.float() * pps).long()` in f32.
                    (ti as f32 * cfg.video_seconds_per_grid() as f32 * pps as f32) as i64
                }
            };
            let (gh, gw) = ((h / m) as i64, (w / m) as i64);
            let mut out = Vec::with_capacity(t * (gh * gw) as usize);
            for ti in 0..t {
                let tv = t_index(ti);
                for hi in 0..gh {
                    for wi in 0..gw {
                        out.push([tv, hi, wi]);
                    }
                }
            }
            out
        }
    }
}

struct Scan<'a> {
    cfg: &'a Config,
    tokens: &'a [u32],
    media: &'a [MediaMeta],
    positions: Vec<[i32; 3]>,
    spans: Vec<MediaSpan>,
    /// Max position of the last appended piece (HF `llm_pos_ids_list[-1].max()`).
    last: i64,
    next_media: usize,
    at: usize,
}

impl Scan<'_> {
    fn kind(&self, tok: u32) -> Kind {
        let c = self.cfg;
        match tok {
            t if t == c.image_token_id => Kind::Image,
            t if t == c.video_token_id => Kind::Video,
            t if t == c.audio_token_id => Kind::Audio,
            _ => Kind::Text,
        }
    }

    fn text(&mut self, pos: i64) {
        self.positions.push([pos as i32; 3]);
        self.at += 1;
    }

    /// Placeholder run of `kind` starting at `self.at` (maximal).
    fn run_len(&self, kind: Kind) -> usize {
        self.tokens[self.at..].iter().take_while(|&&t| self.kind(t) == kind).count()
    }

    /// The next media item, which must have `modality`.
    fn take_media(&mut self, modality: Modality) -> Result<usize> {
        let i = self.next_media;
        match self.media.get(i) {
            Some(m) if m.modality == modality => {
                self.next_media += 1;
                Ok(i)
            }
            Some(m) => Err(Error::invalid(format!(
                "{modality:?} placeholders at {} but media item {i} is {:?}",
                self.at, m.modality
            ))),
            None => Err(Error::invalid(format!("{modality:?} placeholders at {} without a media item", self.at))),
        }
    }

    /// Append `len` placeholder tokens of media `idx` (rows `offset..`) at
    /// `st + rel`.
    fn piece(&mut self, kind: Kind, idx: usize, offset: usize, st: i64, rel: &[[i64; 3]]) -> Result<()> {
        let len = rel.len();
        if len == 0 {
            return Ok(());
        }
        if self.at + len > self.tokens.len() || self.run_len(kind) < len {
            return Err(Error::invalid(format!(
                "expected {len} {:?} placeholders at {} for media {idx}",
                kind.modality(),
                self.at
            )));
        }
        self.spans.push(MediaSpan { start: self.at, len, media: idx, offset });
        let mut max = i64::MIN;
        for p in rel {
            let q = [st + p[0], st + p[1], st + p[2]];
            max = max.max(q[0]).max(q[1]).max(q[2]);
            self.positions.push(q.map(|x| x as i32));
        }
        self.last = max;
        self.at += len;
        Ok(())
    }

    /// A standalone image/video/audio placeholder run.
    fn media_run(&mut self, kind: Kind) -> Result<()> {
        let idx = self.take_media(kind.modality())?;
        let rel = media_positions(self.cfg, &self.media[idx]);
        let len = self.run_len(kind);
        if len != rel.len() {
            return Err(Error::invalid(format!(
                "placeholder run of {len} tokens at {} does not match media {idx} ({} tokens)",
                self.at,
                rel.len()
            )));
        }
        self.piece(kind, idx, 0, self.last + 1, &rel)
    }

    /// `<|vision_bos|><|audio_bos|>` + interleaved video/audio chunks +
    /// `<|audio_eos|><|vision_eos|>` (`use_audio_in_video`): both bos tokens
    /// share one position, video and audio count from the same start and
    /// alternate in `seconds_per_chunk` chunks, both eos tokens share the
    /// position after the last chunk.
    fn interleaved(&mut self) -> Result<()> {
        let bos = self.last + 1;
        self.text(bos);
        self.text(bos);
        self.last = bos;
        let st = bos + 1;
        let v = self.take_media(Modality::Video)?;
        let a = self.take_media(Modality::Audio)?;
        let (vrel, arel) = (media_positions(self.cfg, &self.media[v]), media_positions(self.cfg, &self.media[a]));
        let [vchunks, achunks] = interleave_chunks(self.cfg, &self.media[v], &self.media[a]);
        for j in 0..vchunks.len().max(achunks.len()) {
            if let Some(&(s, e)) = vchunks.get(j) {
                let st = self.chunk_start(st);
                self.piece(Kind::Video, v, s, st, &vrel[s..e])?;
            }
            if let Some(&(s, e)) = achunks.get(j) {
                let st = self.chunk_start(st);
                self.piece(Kind::Audio, a, s, st, &arel[s..e])?;
            }
        }
        if self.at + 2 > self.tokens.len()
            || self.tokens[self.at..self.at + 2].iter().any(|&t| self.kind(t) != Kind::Text)
        {
            return Err(Error::invalid(format!("video with audio at {} is not closed by two end tokens", self.at)));
        }
        let eos = self.last + 1;
        self.text(eos);
        self.text(eos);
        self.last = eos;
        Ok(())
    }

    /// Start of every interleaved chunk: the shared `st` (the `flaws`
    /// feature can make it continue from the previous chunk instead).
    fn chunk_start(&self, st: i64) -> i64 {
        #[cfg(feature = "flaws")]
        if crate::flaws::flaw() == crate::flaws::ModelFlaw::OmniSequentialTmrope {
            return self.last + 1;
        }
        st
    }

    fn interleave_starts(&self) -> bool {
        let c = self.cfg;
        self.tokens.get(self.at..self.at + 3)
            == Some(&[c.vision_start_token_id, c.audio_start_token_id, c.video_token_id][..])
    }
}

/// HF `get_rope_index` for one sequence, as a left-to-right scan: text
/// tokens continue from the last piece's max position; an image/video run
/// places `(t_index, row, col)` at that start (`t_index = t * second_per_grid
/// * position_id_per_seconds`), an audio run counts up from it; a video
/// directly preceded by `<|vision_bos|><|audio_bos|>` is interleaved with
/// its soundtrack (the next media item, see [`Scan::interleaved`]).
///
/// HF decides interleaving for the whole batch (`use_audio_in_video`); here
/// it is read off each video's prompt, which agrees whenever HF's flag
/// matches the prompt.
pub fn layout(cfg: &Config, tokens: &[u32], media: &[MediaMeta]) -> Result<SequenceLayout> {
    let m = cfg.vision.spatial_merge_size;
    for meta in media {
        let [t, h, w] = meta.grid;
        match meta.modality {
            Modality::Image | Modality::Video => {
                if t == 0 || h == 0 || w == 0 || !h.is_multiple_of(m) || !w.is_multiple_of(m) {
                    return Err(Error::invalid(format!("grid {:?} not divisible by merge size {m}", meta.grid)));
                }
            }
            Modality::Audio => {
                if h != 1 || w != 1 || audio_tokens(t) == 0 {
                    return Err(Error::invalid(format!("audio grid {:?} must be [frames >= 3, 1, 1]", meta.grid)));
                }
            }
            Modality::Text => return Err(Error::invalid("text is not a media item")),
        }
    }
    let mut s = Scan {
        cfg,
        tokens,
        media,
        positions: Vec::with_capacity(tokens.len()),
        spans: Vec::new(),
        last: -1,
        next_media: 0,
        at: 0,
    };
    while s.at < tokens.len() {
        match s.kind(tokens[s.at]) {
            Kind::Text if s.interleave_starts() => s.interleaved()?,
            Kind::Text => {
                s.last += 1;
                s.text(s.last);
            }
            kind => s.media_run(kind)?,
        }
    }
    if s.next_media != media.len() {
        return Err(Error::invalid(format!("{} media items but placeholders for {}", media.len(), s.next_media)));
    }
    let next_position = s.positions.iter().flatten().copied().max().map_or(0, |x| x + 1);
    Ok(SequenceLayout { positions: s.positions, spans: s.spans, next_position })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn contiguous_sections_assign_axes() {
        let f = vec![1.0; 6];
        let a = mrope_angles(&[[1, 2, 3]], &f, [1, 2, 3]);
        assert_eq!(a, [1.0, 2.0, 2.0, 3.0, 3.0, 3.0]);
    }

    #[test]
    fn chunks_split_at_multiples() {
        assert_eq!(chunk_bounds(&[0, 0, 25, 50, 50, 75, 100], 50), [(0, 3), (3, 6), (6, 7)]);
        assert_eq!(chunk_bounds(&[0, 1, 2], 50), [(0, 3)]);
        // A jump over two boundaries still opens a single new chunk per element.
        assert_eq!(chunk_bounds(&[0, 120, 121], 50), [(0, 1), (1, 2), (2, 3)]);
    }

    #[test]
    fn windows_clip_and_skip_empty() {
        // 1 frame of 3x3 merged tokens, 2x2 windows: 4 windows (4, 2, 2, 1).
        let (idx, sizes) = window_index([1, 6, 6], 2, 2);
        assert_eq!(idx, [0, 1, 3, 4, 2, 5, 6, 7, 8]);
        assert_eq!(sizes, [4, 2, 2, 1]);
        // Divisible grid: HF pads a whole empty window, which is dropped.
        let (idx, sizes) = window_index([2, 4, 4], 2, 2);
        assert_eq!(idx, [0, 1, 2, 3, 4, 5, 6, 7]);
        assert_eq!(sizes, [4, 4]);
    }
}
