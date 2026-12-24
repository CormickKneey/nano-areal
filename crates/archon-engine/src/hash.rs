use archon_core::{MediaInput, MediaSpan, Modality};
use archon_nn::BlockHash;
use sha2::{Digest, Sha256};

use crate::request::Weights;

#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct MediaHash(pub [u8; 32]);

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
