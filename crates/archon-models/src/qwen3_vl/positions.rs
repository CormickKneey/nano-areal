use archon_core::{Error, MediaMeta, MediaSpan, Modality, Result, SequenceLayout};

use super::config::Config;

pub fn block_order(h: usize, w: usize, m: usize) -> Vec<(usize, usize)> {
    let mut out = Vec::with_capacity(h * w);
    for br in 0..h / m {
        for bc in 0..w / m {
            for ir in 0..m {
                for ic in 0..m {
                    out.push((br * m + ir, bc * m + ic));
                }
            }
        }
    }
    out
}

fn axis_taps(index: usize, size: usize, side: usize) -> ([usize; 2], [f32; 2]) {
    let src = index as f32 * (side - 1) as f32 / (size.saturating_sub(1).max(1)) as f32;
    let floor = src.floor();
    let mut taps = [0; 2];
    let mut weights = [0.0; 2];
    for off in 0..2 {
        taps[off] = (floor as i64 + off as i64).clamp(0, side as i64 - 1) as usize;
        let distance = (src - floor - off as f32).abs();
        weights[off] = (1.0 - distance).max(0.0);
    }
    (taps, weights)
}

pub fn pos_embed_taps(grid: [usize; 3], side: usize, m: usize) -> (Vec<u32>, Vec<f32>) {
    let [t, h, w] = grid;
    let mut idx = Vec::with_capacity(t * h * w * 4);
    let mut wts = Vec::with_capacity(t * h * w * 4);
    let frame: Vec<_> =
        block_order(h, w, m).into_iter().map(|(r, c)| (axis_taps(r, h, side), axis_taps(c, w, side))).collect();
    for _ in 0..t {
        for ((ht, hw), (wt, ww)) in &frame {
            for a in 0..2 {
                for b in 0..2 {
                    idx.push((ht[a] * side + wt[b]) as u32);
                    wts.push(hw[a] * ww[b]);
                }
            }
        }
    }
    (idx, wts)
}

pub fn inv_freq(dim: usize, theta: f64) -> Vec<f32> {
    let base = theta as f32;
    (0..dim / 2).map(|j| 1.0 / base.powf((2 * j) as f32 / dim as f32)).collect()
}

pub fn vision_rope_angles(grid: [usize; 3], m: usize, head_dim: usize, theta: f64) -> Vec<f32> {
    let [t, h, w] = grid;
    let f = inv_freq(head_dim / 2, theta);
    let frame: Vec<f32> = block_order(h, w, m)
        .into_iter()
        .flat_map(|(r, c)| f.iter().map(move |x| r as f32 * x).chain(f.iter().map(move |x| c as f32 * x)))
        .collect();
    frame.repeat(t)
}

pub fn mrope_angles(positions: &[[i32; 3]], inv_freq: &[f32], section: [usize; 3]) -> Vec<f32> {
    let axis_of: Vec<usize> = (0..inv_freq.len())
        .map(|j| match j % 3 {
            1 if j < section[1] * 3 => 1,
            2 if j < section[2] * 3 => 2,
            _ => 0,
        })
        .collect();
    positions.iter().flat_map(|p| inv_freq.iter().zip(&axis_of).map(move |(f, &a)| p[a] as f32 * f)).collect()
}

#[derive(Copy, Clone, PartialEq, Eq)]
enum Kind {
    Text,
    Image,
    Video,
}

pub fn layout(cfg: &Config, tokens: &[u32], media: &[MediaMeta]) -> Result<SequenceLayout> {
    let m = cfg.vision.spatial_merge_size;
    let kind = |tok: u32| match tok {
        t if t == cfg.image_token_id => Kind::Image,
        t if t == cfg.video_token_id => Kind::Video,
        _ => Kind::Text,
    };
    for meta in media {
        let [t, h, w] = meta.grid;
        if !matches!(meta.modality, Modality::Image | Modality::Video) {
            return Err(Error::unsupported(format!("qwen3_vl cannot take {:?} media", meta.modality)));
        }
        if t == 0 || h % m != 0 || w % m != 0 || h == 0 || w == 0 {
            return Err(Error::invalid(format!("grid {:?} not divisible by merge size {m}", meta.grid)));
        }
    }
    let mut images = media.iter().enumerate().filter(|(_, x)| x.modality == Modality::Image);
    let mut videos = media.iter().enumerate().filter(|(_, x)| x.modality == Modality::Video).peekable();
    let mut frame = 0usize;

    let mut positions = Vec::with_capacity(tokens.len());
    let mut spans = Vec::new();
    let mut cur: i32 = 0;
    let mut start = 0;
    while start < tokens.len() {
        let k = kind(tokens[start]);
        let end = start + tokens[start..].iter().take_while(|&&t| kind(t) == k).count();
        let len = end - start;
        let (idx, t, h, w, offset) = match k {
            Kind::Text => {
                positions.extend((0..len as i32).map(|i| [cur + i; 3]));
                cur += len as i32;
                start = end;
                continue;
            }
            Kind::Image => {
                let (i, meta) = images
                    .next()
                    .ok_or_else(|| Error::invalid(format!("image placeholders at {start} without an image")))?;
                let [t, h, w] = meta.grid;
                (i, t, h, w, 0)
            }
            Kind::Video => {
                let &(i, meta) = videos
                    .peek()
                    .ok_or_else(|| Error::invalid(format!("video placeholders at {start} without a video")))?;
                let [t, h, w] = meta.grid;
                let offset = frame * cfg.tokens_per_frame(h, w);
                frame += 1;
                if frame == t {
                    videos.next();
                    frame = 0;
                }
                (i, 1, h, w, offset)
            }
        };
        let (gh, gw) = (h / m, w / m);
        if len != t * gh * gw {
            return Err(Error::invalid(format!(
                "placeholder run of {len} tokens at {start} does not match media {idx} ({} tokens)",
                t * gh * gw
            )));
        }
        for ti in 0..t as i32 {
            for hi in 0..gh as i32 {
                for wi in 0..gw as i32 {
                    positions.push([cur + ti, cur + hi, cur + wi]);
                }
            }
        }
        spans.push(MediaSpan { start, len, media: idx, offset });
        cur += (t.max(gh).max(gw)) as i32;
        start = end;
    }
    if images.next().is_some() || videos.peek().is_some() {
        return Err(Error::invalid("more media items than placeholder runs"));
    }
    let next_position = positions.iter().flatten().copied().max().map_or(0, |x| x + 1);
    Ok(SequenceLayout { positions, spans, next_position })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn interleaved_sections_assign_axes() {
        let f = vec![1.0; 16];
        let a = mrope_angles(&[[1, 2, 3]], &f, [6, 5, 5]);
        let axes: Vec<i32> = a.iter().map(|&x| x as i32).collect();
        assert_eq!(axes, [1, 2, 3, 1, 2, 3, 1, 2, 3, 1, 2, 3, 1, 2, 3, 1]);
    }

    #[test]
    fn corner_patches_hit_corner_embeddings() {
        let (idx, w) = pos_embed_taps([1, 4, 6], 8, 2);
        assert_eq!((idx[0], w[0]), (0, 1.0));
        let last = idx.len() - 4;
        let (i, wt) = (&idx[last..], &w[last..]);
        let best = wt.iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1)).unwrap().0;
        assert_eq!((i[best], wt[best]), (63, 1.0));
    }
}
