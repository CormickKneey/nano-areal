//! Content hashes: media items and KV block chains.

use archon_core::{MediaInput, MediaSpan, Modality};
use archon_nn::BlockHash;
use sha2::{Digest, Sha256};

use crate::request::Weights;

/// Content hash of a pre-processed media item.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct MediaHash(pub [u8; 32]);

/// sha256 over modality, grid, shape and the f32 values.
pub fn media_hash(input: &MediaInput) -> MediaHash {
    let mut h = Sha256::new();
    h.update(b"archon-media-v1");
    h.update([match input.meta.modality {
        Modality::Text => 0u8,
        Modality::Image => 1,
        Modality::Video => 2,
        Modality::Audio => 3,
    }]);
    for &g in input.meta.grid.iter().chain(&[usize::MAX]).chain(&input.data.shape) {
        h.update((g as u64).to_le_bytes());
    }
    let mut buf = [0u8; 4096];
    for chunk in input.data.data.chunks(buf.len() / 4) {
        for (dst, v) in buf.chunks_exact_mut(4).zip(chunk) {
            dst.copy_from_slice(&v.to_le_bytes());
        }
        h.update(&buf[..chunk.len() * 4]);
    }
    MediaHash(h.finalize().into())
}

/// Root of a request's block chain: requests share KV only under equal
/// salts and weights.
pub fn chain_root(salt: Option<&str>, weights: Weights) -> BlockHash {
    let mut h = Sha256::new();
    h.update(b"archon-kv-v1");
    if weights == Weights::Base {
        h.update(b"base");
    }
    if let Some(s) = salt {
        h.update([1]);
        h.update(s.as_bytes());
    }
    BlockHash(h.finalize().into())
}

/// Extend `chain` (hashes of blocks `0..chain.len()`) with every further
/// full block of `tokens`. Block `i` hashes its parent, its token ids and,
/// for each placeholder span it overlaps, the media item's hash and the
/// embedding rows it carries — so equal hashes mean equal keys/values (a
/// token's positions follow from everything before it).
pub fn extend_chain(
    chain: &mut Vec<BlockHash>,
    root: &BlockHash,
    tokens: &[u32],
    spans: &[MediaSpan],
    media: &[MediaHash],
    block_size: usize,
    with_media: bool,
) {
    for i in chain.len()..tokens.len() / block_size {
        let (a, b) = (i * block_size, (i + 1) * block_size);
        let mut h = Sha256::new();
        h.update(chain.last().unwrap_or(root).0);
        for t in &tokens[a..b] {
            h.update(t.to_le_bytes());
        }
        if with_media {
            for s in spans.iter().filter(|s| s.start < b && s.start + s.len > a) {
                let first = s.start.max(a);
                h.update(media[s.media].0);
                for v in [first - a, s.offset + first - s.start, (s.start + s.len).min(b) - first] {
                    h.update((v as u64).to_le_bytes());
                }
            }
        }
        chain.push(BlockHash(h.finalize().into()));
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use archon_core::{HostTensor, MediaMeta};

    fn image(v: f32) -> MediaInput {
        let meta = MediaMeta { modality: Modality::Image, grid: [1, 2, 2] };
        MediaInput { meta, data: HostTensor::new(vec![4, 3], vec![v; 12]).unwrap() }
    }

    #[test]
    fn chains_separate_media_content_salt_weights_and_tokens() {
        let (img, other) = (media_hash(&image(0.5)), media_hash(&image(0.25)));
        assert_ne!(img, other);
        // 2 text, 4 placeholders, 2 text; blocks of 4.
        let tokens = [1, 2, 9, 9, 9, 9, 3, 4];
        let spans = [MediaSpan { start: 2, len: 4, media: 0, offset: 0 }];
        let chain = |media: MediaHash, salt: Option<&str>, tokens: &[u32]| {
            let mut c = Vec::new();
            extend_chain(&mut c, &chain_root(salt, Weights::Policy), tokens, &spans, &[media], 4, true);
            c
        };
        let base = chain(img, None, &tokens);
        assert_eq!(base.len(), 2);
        assert_eq!(base, chain(img, None, &tokens));
        let swapped = chain(other, None, &tokens);
        assert!(swapped[0] != base[0] && swapped[1] != base[1]);
        assert!(chain(img, Some("a"), &tokens)[0] != base[0]);
        let mut on_base = Vec::new();
        extend_chain(&mut on_base, &chain_root(None, Weights::Base), &tokens, &spans, &[img], 4, true);
        assert!(on_base[0] != base[0]);
        let mut t2 = tokens;
        t2[7] = 5;
        let edited = chain(img, None, &t2);
        assert!(edited[0] == base[0] && edited[1] != base[1]);
        // Incremental extension equals the one-shot chain.
        let mut c = Vec::new();
        let root = chain_root(None, Weights::Policy);
        extend_chain(&mut c, &root, &tokens[..5], &spans, &[img], 4, true);
        extend_chain(&mut c, &root, &tokens, &spans, &[img], 4, true);
        assert_eq!(c, base);
    }
}
