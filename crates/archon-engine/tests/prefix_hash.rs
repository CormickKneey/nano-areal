use archon_core::{HostTensor, MediaInput, MediaMeta, MediaSpan, Modality};
use archon_engine::hash::{chain_root, extend_chain, media_hash};
use archon_engine::{MediaHash, MediaItem, Weights};
use archon_nn::BlockHash;

const BLOCK: usize = 4;
const TOKENS: [u32; 8] = [1, 2, 9, 9, 9, 9, 3, 4];
const SPAN: MediaSpan = MediaSpan { start: 2, len: 4, media: 0, offset: 0 };

fn media(modality: Modality, grid: [usize; 3], shape: Vec<usize>, v: f32) -> MediaInput {
    let n = shape.iter().product();
    MediaInput { meta: MediaMeta { modality, grid }, data: HostTensor::new(shape, vec![v; n]).unwrap() }
}

fn image(v: f32) -> MediaInput {
    media(Modality::Image, [1, 2, 2], vec![4, 3], v)
}

fn chain_of(
    root: &BlockHash,
    tokens: &[u32],
    spans: &[MediaSpan],
    media: &[MediaHash],
    with_media: bool,
) -> Vec<BlockHash> {
    let mut chain = Vec::new();
    extend_chain(&mut chain, root, tokens, spans, media, BLOCK, with_media);
    chain
}

fn policy_chain(tokens: &[u32], img: MediaHash) -> Vec<BlockHash> {
    chain_of(&chain_root(None, Weights::Policy), tokens, &[SPAN], &[img], true)
}

#[test]
fn media_hash_is_a_function_of_modality_grid_shape_and_content() {
    let base = image(0.5);
    assert_eq!(media_hash(&base), media_hash(&image(0.5)));
    let variants = [
        image(0.25),
        media(Modality::Video, [1, 2, 2], vec![4, 3], 0.5),
        media(Modality::Audio, [1, 2, 2], vec![4, 3], 0.5),
        media(Modality::Text, [1, 2, 2], vec![4, 3], 0.5),
        media(Modality::Image, [2, 1, 2], vec![4, 3], 0.5),
        media(Modality::Image, [1, 2, 2], vec![3, 4], 0.5),
        media(Modality::Image, [1, 2, 2], vec![12], 0.5),
        media(Modality::Image, [1, 2, 2], vec![4, 3], -0.5),
    ];
    let mut seen = vec![media_hash(&base)];
    for v in &variants {
        let h = media_hash(v);
        assert!(!seen.contains(&h), "{v:?}");
        seen.push(h);
    }
    let mut one_value = image(0.5);
    one_value.data.data[11] = 0.75;
    assert_ne!(media_hash(&one_value), media_hash(&base));
}

#[test]
fn media_hash_covers_inputs_larger_than_one_hash_buffer() {
    let big = media(Modality::Video, [2, 32, 32], vec![2048, 3], 1.0);
    let mut tail = big.clone();
    *tail.data.data.last_mut().unwrap() = 2.0;
    assert_ne!(media_hash(&big), media_hash(&tail));
}

#[test]
fn media_item_new_is_keyed_by_its_media_hash() {
    let item = MediaItem::new(image(0.5));
    assert_eq!(item.hash, media_hash(&image(0.5)));
    assert_eq!(*item.input, image(0.5));
    let other = MediaItem::with_hash(item.input.clone(), MediaHash([7; 32]));
    assert_eq!(other.hash, MediaHash([7; 32]));
}

#[test]
fn chain_roots_separate_salts_and_weights() {
    let roots = [
        chain_root(None, Weights::Policy),
        chain_root(None, Weights::Base),
        chain_root(Some(""), Weights::Policy),
        chain_root(Some("a"), Weights::Policy),
        chain_root(Some("a"), Weights::Base),
        chain_root(Some("b"), Weights::Policy),
    ];
    for (i, a) in roots.iter().enumerate() {
        for b in &roots[i + 1..] {
            assert_ne!(a, b);
        }
    }
    assert_eq!(chain_root(Some("a"), Weights::Base), chain_root(Some("a"), Weights::Base));
}

#[test]
fn a_chain_hashes_only_full_blocks() {
    let img = media_hash(&image(0.5));
    let root = chain_root(None, Weights::Policy);
    for (n, blocks) in [(0, 0), (3, 0), (4, 1), (7, 1), (8, 2)] {
        assert_eq!(chain_of(&root, &TOKENS[..n], &[SPAN], &[img], true).len(), blocks, "{n} tokens");
    }
}

#[test]
fn extending_a_chain_equals_hashing_it_whole() {
    let img = media_hash(&image(0.5));
    let root = chain_root(None, Weights::Policy);
    let whole = policy_chain(&TOKENS, img);
    let mut chain = Vec::new();
    for n in [1, 5, 5, 8] {
        extend_chain(&mut chain, &root, &TOKENS[..n], &[SPAN], &[img], BLOCK, true);
    }
    assert_eq!(chain, whole);
}

#[test]
fn a_block_hash_commits_to_every_earlier_block() {
    let img = media_hash(&image(0.5));
    let base = policy_chain(&TOKENS, img);
    let mut late = TOKENS;
    late[7] = 5;
    let late = policy_chain(&late, img);
    assert_eq!(late[0], base[0]);
    assert_ne!(late[1], base[1]);
    let mut early = TOKENS;
    early[0] = 5;
    let early = policy_chain(&early, img);
    assert!(early[0] != base[0] && early[1] != base[1]);
}

#[test]
fn chains_separate_media_content_salt_and_weights() {
    let (img, other) = (media_hash(&image(0.5)), media_hash(&image(0.25)));
    let base = policy_chain(&TOKENS, img);
    let swapped = policy_chain(&TOKENS, other);
    assert!(swapped[0] != base[0] && swapped[1] != base[1]);
    for root in [chain_root(Some("a"), Weights::Policy), chain_root(None, Weights::Base)] {
        let c = chain_of(&root, &TOKENS, &[SPAN], &[img], true);
        assert!(c[0] != base[0] && c[1] != base[1]);
    }
}

#[test]
fn block_hashes_commit_to_where_media_sits_in_the_block() {
    let img = media_hash(&image(0.5));
    let root = chain_root(None, Weights::Policy);
    let base = chain_of(&root, &TOKENS, &[SPAN], &[img], true);
    let shifted = MediaSpan { start: 3, len: 3, ..SPAN };
    assert_ne!(chain_of(&root, &TOKENS, &[shifted], &[img], true)[0], base[0]);
    let offset = MediaSpan { offset: 1, ..SPAN };
    let c = chain_of(&root, &TOKENS, &[offset], &[img], true);
    assert!(c[0] != base[0] && c[1] != base[1]);
    let shorter = MediaSpan { len: 3, ..SPAN };
    let c = chain_of(&root, &TOKENS, &[shorter], &[img], true);
    assert_eq!(c[0], base[0]);
    assert_ne!(c[1], base[1]);
}

#[test]
fn a_chain_without_media_ignores_spans_and_media() {
    let (img, other) = (media_hash(&image(0.5)), media_hash(&image(0.25)));
    let root = chain_root(None, Weights::Policy);
    let plain = chain_of(&root, &TOKENS, &[], &[], false);
    assert_eq!(chain_of(&root, &TOKENS, &[SPAN], &[img], false), plain);
    assert_eq!(chain_of(&root, &TOKENS, &[SPAN], &[other], false), plain);
    assert_eq!(chain_of(&root, &TOKENS, &[], &[], true), plain);
    assert_ne!(chain_of(&root, &TOKENS, &[SPAN], &[img], true), plain);
}
