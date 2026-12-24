use archon_core::tensor::sdpa;
use archon_core::{AttentionStore, AttnMask, DType, Error, KvStore, Modality, ModelSpec, SeqId, SpecialTokens, Tensor};
use archon_nn::{BlockAllocator, BlockHash, DenseStore, PagedConfig, PagedStore, PrefixHit};
use archon_reference::Reference;

type T = Tensor<Reference>;
type Paged = PagedStore<Reference>;
type Dense = DenseStore<Reference>;

const HQ: usize = 2;
const HKV: usize = 1;
const D: usize = 4;
const LAYERS: usize = 2;
const BS: usize = 2;
const SCALE: f32 = 0.5;

fn h(i: u8) -> BlockHash {
    BlockHash([i; 32])
}

fn invalid<V: std::fmt::Debug>(r: archon_core::Result<V>) -> bool {
    matches!(r, Err(Error::Invalid(_)))
}

fn config(num_blocks: usize) -> PagedConfig {
    PagedConfig { num_layers: LAYERS, num_blocks, block_size: BS, kv_heads: HKV, head_dim: D, dtype: DType::F32 }
}

fn paged(num_blocks: usize) -> Paged {
    PagedStore::new(config(num_blocks)).unwrap()
}

fn rows(n: usize, heads: usize, seed: usize) -> T {
    let v: Vec<f32> = (0..n * heads * D).map(|i| ((i * 37 + seed * 11) % 29) as f32 / 29.0 - 0.5).collect();
    T::from_f32(&v, &[n, heads, D]).unwrap()
}

fn host(x: &T) -> Vec<f32> {
    x.to_vec_f32().unwrap()
}

struct Prompt {
    id: SeqId,
    layers: Vec<[T; 3]>,
}

fn data(n: usize, seed: usize) -> Vec<[T; 3]> {
    (0..LAYERS)
        .map(|l| {
            let s = 3 * (seed * LAYERS + l);
            [rows(n, HQ, s), rows(n, HKV, s + 1), rows(n, HKV, s + 2)]
        })
        .collect()
}

fn prompt<S: KvStore<Reference>>(store: &mut S, n: usize, seed: usize) -> Prompt {
    Prompt { id: store.add_seq(), layers: data(n, seed) }
}

fn step<S: KvStore<Reference>>(store: &mut S, batch: &[(&Prompt, usize, usize)]) -> Vec<T> {
    let plan: Vec<(SeqId, usize)> = batch.iter().map(|&(p, _, n)| (p.id, n)).collect();
    store.begin(&plan).unwrap();
    let outs = (0..LAYERS)
        .map(|l| {
            let part = |i: usize| {
                let parts: Vec<T> =
                    batch.iter().map(|&(p, at, n)| p.layers[l][i].slice(0, at, at + n).unwrap()).collect();
                T::concat(&parts.iter().collect::<Vec<_>>(), 0).unwrap()
            };
            store.attend(l, &part(0), &part(1), &part(2), SCALE).unwrap()
        })
        .collect();
    store.commit().unwrap();
    outs
}

fn causal(qkv: &[T; 3]) -> T {
    let n = qkv[0].shape()[0];
    let heads = |t: &T, h: usize| t.permute(&[1, 0, 2]).unwrap().reshape(&[1, h, n, D]).unwrap();
    let o = sdpa(&heads(&qkv[0], HQ), &heads(&qkv[1], HKV), &heads(&qkv[2], HKV), SCALE, AttnMask::Causal).unwrap();
    o.reshape(&[HQ, n, D]).unwrap().permute(&[1, 0, 2]).unwrap()
}

fn concat(parts: &[T]) -> T {
    T::concat(&parts.iter().collect::<Vec<_>>(), 0).unwrap()
}

#[test]
fn allocator_hands_out_free_blocks_in_ascending_order() {
    let mut a = BlockAllocator::new(3);
    assert_eq!((a.num_blocks(), a.num_free(), a.num_available(), a.num_cached()), (3, 3, 3, 0));
    assert_eq!([a.alloc(), a.alloc(), a.alloc(), a.alloc()], [Some(0), Some(1), Some(2), None]);
    assert_eq!((a.refs(0), a.refs(2), a.num_free()), (1, 1, 0));
    assert_eq!(BlockAllocator::new(0).alloc(), None);
}

#[test]
fn unhashed_blocks_return_to_the_free_list_after_their_last_release() {
    let mut a = BlockAllocator::new(2);
    let b = a.alloc().unwrap();
    a.retain(b).unwrap();
    a.release(b).unwrap();
    assert_eq!((a.refs(b), a.num_free(), a.num_evictable()), (1, 1, 0));
    a.release(b).unwrap();
    assert_eq!((a.refs(b), a.num_free(), a.num_evictable()), (0, 2, 0));
    assert_eq!(a.alloc(), Some(b));
}

#[test]
fn cached_blocks_are_evicted_least_recently_released_first() {
    let mut a = BlockAllocator::new(4);
    let blocks: Vec<u32> = (0..4).map(|_| a.alloc().unwrap()).collect();
    for (i, &b) in blocks.iter().enumerate().take(3) {
        assert!(a.register(b, h(i as u8)).unwrap());
    }
    assert!(!a.register(blocks[3], h(0)).unwrap());
    assert_eq!((a.lookup(&h(0)), a.hash(blocks[3]), a.num_cached()), (Some(blocks[0]), None, 3));
    for &b in blocks.iter().rev() {
        a.release(b).unwrap();
    }
    assert_eq!((a.num_free(), a.num_evictable(), a.num_available()), (1, 3, 4));
    a.retain(blocks[0]).unwrap();
    assert_eq!((a.refs(blocks[0]), a.num_evictable(), a.hash(blocks[0])), (1, 2, Some(h(0))));
    assert_eq!(a.alloc(), Some(blocks[3]));
    assert_eq!(a.alloc(), Some(blocks[2]));
    assert_eq!(a.lookup(&h(2)), None);
    assert_eq!(a.lookup(&h(1)), Some(blocks[1]));
    assert_eq!(a.alloc(), Some(blocks[1]));
    assert_eq!((a.alloc(), a.hash(blocks[1]), a.num_cached()), (None, None, 1));
    assert!(a.retain(blocks[1]).is_ok() && a.retain(99).is_err());
}

#[test]
fn reset_cache_frees_evictable_blocks_and_forgets_every_hash() {
    let mut a = BlockAllocator::new(2);
    let (x, y) = (a.alloc().unwrap(), a.alloc().unwrap());
    a.register(x, h(1)).unwrap();
    a.register(y, h(2)).unwrap();
    a.release(x).unwrap();
    a.reset_cache();
    assert_eq!((a.num_free(), a.num_evictable(), a.num_cached(), a.hash(y)), (1, 0, 0, None));
    assert_eq!((a.lookup(&h(1)), a.lookup(&h(2))), (None, None));
    a.release(y).unwrap();
    assert_eq!(a.num_free(), 2);
}

#[test]
fn unregister_uncaches_a_referenced_block_without_freeing_it() {
    let mut a = BlockAllocator::new(2);
    let (x, y) = (a.alloc().unwrap(), a.alloc().unwrap());
    a.register(x, h(1)).unwrap();
    a.unregister(x).unwrap();
    assert_eq!((a.refs(x), a.hash(x), a.lookup(&h(1)), a.num_cached()), (1, None, None, 0));
    a.unregister(y).unwrap();
    assert!(a.register(y, h(1)).unwrap());
    a.release(x).unwrap();
    assert_eq!((a.num_free(), a.num_evictable()), (1, 0));
}

#[test]
fn allocator_misuse_is_invalid() {
    let mut a = BlockAllocator::new(2);
    let x = a.alloc().unwrap();
    a.register(x, h(1)).unwrap();
    assert!(invalid(a.retain(1)) && invalid(a.retain(2)));
    assert!(invalid(a.release(1)) && invalid(a.release(2)));
    assert!(invalid(a.register(1, h(2))) && invalid(a.register(x, h(2))) && invalid(a.register(7, h(2))));
    assert!(invalid(a.unregister(1)) && invalid(a.unregister(7)));
    assert_eq!((a.refs(7), a.hash(7)), (0, None));
    a.release(x).unwrap();
    assert!(invalid(a.release(x)) && invalid(a.unregister(x)) && invalid(a.register(x, h(3))));
}

#[test]
fn permute_free_reorders_the_next_allocations() {
    let mut a = BlockAllocator::new(3);
    a.permute_free(|free| free.reverse());
    assert_eq!([a.alloc(), a.alloc(), a.alloc()], [Some(2), Some(1), Some(0)]);
}

#[test]
fn paged_config_sizes_follow_the_model_and_the_byte_budget() {
    let spec = ModelSpec {
        model_type: "m".into(),
        vocab_size: 10,
        hidden_size: 8,
        num_layers: 3,
        num_kv_heads: 2,
        head_dim: 16,
        dtype: DType::BF16,
        modalities: vec![Modality::Text],
        special: SpecialTokens::default(),
    };
    let cfg = PagedConfig::for_model(&spec, 16, 10);
    let want =
        PagedConfig { num_layers: 3, num_blocks: 10, block_size: 16, kv_heads: 2, head_dim: 16, dtype: DType::BF16 };
    assert_eq!(cfg, want);
    assert_eq!(cfg.bytes_per_token(), 2 * 3 * 2 * 16 * 2);
    let block = cfg.bytes_per_token() * 16;
    for (bytes, blocks) in [(0, 0), (block - 1, 0), (block, 1), (5 * block + block / 2, 5)] {
        assert_eq!(cfg.with_budget(bytes), PagedConfig { num_blocks: blocks, ..cfg }, "{bytes}");
    }
}

#[test]
fn paged_store_rejects_empty_or_non_float_pools_as_config_errors() {
    for cfg in [
        PagedConfig { block_size: 0, ..config(4) },
        config(0),
        PagedConfig { dtype: DType::I32, ..config(4) },
        PagedConfig { dtype: DType::U32, ..config(4) },
    ] {
        assert!(matches!(PagedStore::<Reference>::new(cfg), Err(Error::Config(_))), "{cfg:?}");
    }
}

#[test]
fn paged_pools_hold_one_zeroed_key_and_value_row_per_slot_and_layer() {
    for dtype in [DType::F32, DType::BF16, DType::F16] {
        let store = PagedStore::<Reference>::new(PagedConfig { dtype, ..config(3) }).unwrap();
        assert_eq!(
            (store.config(), store.block_size(), store.num_available()),
            (&PagedConfig { dtype, ..config(3) }, BS, 3)
        );
        assert_eq!(store.num_layers(), LAYERS);
        let pools: Vec<&T> = store.pools().collect();
        assert_eq!(pools.len(), 2 * LAYERS);
        for p in pools {
            assert_eq!((p.shape(), p.dtype()), (vec![3 * BS, HKV, D], dtype));
            assert!(host(p).iter().all(|&x| x == 0.0));
        }
    }
}

fn chunked_steps_attend_like_one_causal_pass<S: KvStore<Reference>>(mut store: S) {
    let (a, b) = (prompt(&mut store, 6, 0), prompt(&mut store, 6, 1));
    assert_eq!((store.seq_len(a.id).unwrap(), store.seq_len(b.id).unwrap()), (0, 0));
    let (mut got_a, mut got_b) = (vec![vec![]; LAYERS], vec![vec![]; LAYERS]);
    let (mut at_a, mut at_b) = (0, 0);
    for (na, nb) in [(3, 1), (2, 4), (1, 1)] {
        let outs = step(&mut store, &[(&a, at_a, na), (&b, at_b, nb)]);
        for (l, o) in outs.iter().enumerate() {
            assert_eq!(o.shape(), [na + nb, HQ, D]);
            got_a[l].push(o.slice(0, 0, na).unwrap());
            got_b[l].push(o.slice(0, na, na + nb).unwrap());
        }
        (at_a, at_b) = (at_a + na, at_b + nb);
        assert_eq!((store.seq_len(a.id).unwrap(), store.seq_len(b.id).unwrap()), (at_a, at_b));
    }
    for l in 0..LAYERS {
        assert_eq!(host(&concat(&got_a[l])), host(&causal(&a.layers[l])), "layer {l}");
        assert_eq!(host(&concat(&got_b[l])), host(&causal(&b.layers[l])), "layer {l}");
    }
}

#[test]
fn chunked_steps_attend_like_one_causal_pass_over_the_sequence() {
    chunked_steps_attend_like_one_causal_pass(Dense::new(LAYERS));
    chunked_steps_attend_like_one_causal_pass(paged(6));
}

fn truncation_keeps_a_prefix<S: KvStore<Reference>>(mut store: S) {
    let p = prompt(&mut store, 5, 2);
    step(&mut store, &[(&p, 0, 5)]);
    store.truncate(p.id, 5).unwrap();
    assert!(invalid(store.truncate(p.id, 6)));
    store.truncate(p.id, 3).unwrap();
    assert_eq!(store.seq_len(p.id).unwrap(), 3);
    let other = data(5, 3);
    let edited = Prompt {
        id: p.id,
        layers: (0..LAYERS)
            .map(|l| {
                std::array::from_fn(|i| {
                    concat(&[p.layers[l][i].slice(0, 0, 3).unwrap(), other[l][i].slice(0, 3, 5).unwrap()])
                })
            })
            .collect(),
    };
    let outs = step(&mut store, &[(&edited, 3, 2)]);
    for (l, o) in outs.iter().enumerate() {
        assert_eq!(host(o), host(&causal(&edited.layers[l]).slice(0, 3, 5).unwrap()), "layer {l}");
    }
    store.truncate(p.id, 0).unwrap();
    assert_eq!(store.seq_len(p.id).unwrap(), 0);
    let restart = Prompt { id: p.id, layers: other };
    let outs = step(&mut store, &[(&restart, 0, 2)]);
    let fresh = |l: usize| -> [T; 3] { std::array::from_fn(|i| restart.layers[l][i].slice(0, 0, 2).unwrap()) };
    for (l, o) in outs.iter().enumerate() {
        assert_eq!(host(o), host(&causal(&fresh(l))), "layer {l}");
    }
}

#[test]
fn truncate_keeps_a_prefix_and_rejects_growth() {
    truncation_keeps_a_prefix(Dense::new(LAYERS));
    truncation_keeps_a_prefix(paged(4));
}

fn step_protocol_is_enforced<S: KvStore<Reference>>(mut store: S) {
    let p = prompt(&mut store, 4, 4);
    let ghost = SeqId(77);
    let [q, k, v] = &p.layers[0];
    let (q2, k2, v2) = (q.slice(0, 0, 2).unwrap(), k.slice(0, 0, 2).unwrap(), v.slice(0, 0, 2).unwrap());
    assert!(store.query_lens().is_empty());
    assert!(invalid(store.attend(0, &q2, &k2, &v2, SCALE)));
    assert!(invalid(store.commit()));
    for batch in [&[][..], &[(p.id, 0)], &[(ghost, 1)], &[(p.id, 1), (p.id, 1)]] {
        assert!(invalid(store.begin(batch)), "{batch:?}");
    }
    assert!(invalid(store.seq_len(ghost)) && invalid(store.truncate(ghost, 0)) && invalid(store.remove_seq(ghost)));
    store.begin(&[(p.id, 2)]).unwrap();
    assert_eq!(store.query_lens(), [2]);
    assert!(invalid(store.begin(&[(p.id, 2)])));
    assert!(invalid(store.truncate(p.id, 0)) && invalid(store.remove_seq(p.id)));
    assert!(matches!(store.attend(0, q, k, v, SCALE), Err(Error::Shape(_))));
    assert!(invalid(store.attend(LAYERS, &q2, &k2, &v2, SCALE)));
    store.attend(0, &q2, &k2, &v2, SCALE).unwrap();
    assert!(invalid(store.attend(0, &q2, &k2, &v2, SCALE)));
    assert!(invalid(store.commit()));
    store.abort();
    assert_eq!((store.seq_len(p.id).unwrap(), store.query_lens().len()), (0, 0));
    store.abort();
    let outs = step(&mut store, &[(&p, 0, 2)]);
    assert_eq!(host(&outs[0]), host(&causal(&[q2, k2, v2])));
    store.remove_seq(p.id).unwrap();
    assert!(invalid(store.seq_len(p.id)) && invalid(store.remove_seq(p.id)));
}

#[test]
fn step_protocol_rejects_out_of_order_calls_and_malformed_batches() {
    step_protocol_is_enforced(Dense::new(LAYERS));
    step_protocol_is_enforced(paged(4));
}

#[test]
fn sequence_ids_are_fresh_for_every_added_sequence() {
    let mut dense = Dense::new(LAYERS);
    let mut paged = paged(2);
    for _ in 0..2 {
        let (d, p) = (dense.add_seq(), paged.add_seq());
        dense.remove_seq(d).unwrap();
        paged.remove_seq(p).unwrap();
    }
    assert_eq!((dense.add_seq(), paged.add_seq()), (SeqId(2), SeqId(2)));
    assert_eq!(dense.num_layers(), LAYERS);
}

#[test]
fn paged_attend_rejects_keys_that_do_not_match_the_pool_layout() {
    let mut store = paged(2);
    let s = store.add_seq();
    store.begin(&[(s, 1)]).unwrap();
    let cases = [
        (rows(1, 2, 0), rows(1, 2, 1), rows(1, 2, 2)),
        (
            T::zeros(&[1, HQ, 8], DType::F32).unwrap(),
            T::zeros(&[1, HKV, 8], DType::F32).unwrap(),
            T::zeros(&[1, HKV, 8], DType::F32).unwrap(),
        ),
        (
            rows(1, HQ, 0).cast(DType::BF16).unwrap(),
            rows(1, HKV, 1).cast(DType::BF16).unwrap(),
            rows(1, HKV, 2).cast(DType::BF16).unwrap(),
        ),
    ];
    for (q, k, v) in cases {
        assert!(matches!(store.attend(0, &q, &k, &v, SCALE), Err(Error::Shape(_))), "{:?}", k.shape());
    }
    store.attend(0, &rows(1, HQ, 0), &rows(1, HKV, 1), &rows(1, HKV, 2), SCALE).unwrap();
}

#[test]
fn paged_sequences_grow_by_whole_blocks_and_release_them_on_abort_truncate_and_removal() {
    let mut store = paged(4);
    let p = prompt(&mut store, 6, 5);
    assert!(store.blocks(p.id).unwrap().is_empty());
    let grow: Vec<usize> = (0..4).map(|n| store.blocks_to_grow(p.id, n).unwrap()).collect();
    assert_eq!(grow, [0, 1, 1, 2]);
    step(&mut store, &[(&p, 0, 3)]);
    assert_eq!((store.blocks(p.id).unwrap(), store.num_available()), (&[0, 1][..], 2));
    assert_eq!((store.blocks_to_grow(p.id, 1).unwrap(), store.blocks_to_grow(p.id, 2).unwrap()), (0, 1));
    store.begin(&[(p.id, 3)]).unwrap();
    assert_eq!((store.blocks(p.id).unwrap(), store.num_available()), (&[0, 1, 2][..], 1));
    store.abort();
    assert_eq!((store.blocks(p.id).unwrap(), store.num_available()), (&[0, 1][..], 2));
    store.truncate(p.id, 2).unwrap();
    assert_eq!((store.blocks(p.id).unwrap(), store.num_available()), (&[0][..], 3));
    store.remove_seq(p.id).unwrap();
    assert_eq!(store.num_available(), 4);
    assert!(invalid(store.blocks(p.id)) && invalid(store.blocks_to_grow(p.id, 1)));
}

#[test]
fn paged_steps_beyond_the_free_blocks_are_capacity_errors() {
    let mut store = paged(3);
    let (a, b) = (store.add_seq(), store.add_seq());
    assert!(matches!(store.begin(&[(a, 4), (b, 3)]), Err(Error::Capacity(_))));
    assert_eq!((store.num_available(), store.query_lens().len()), (3, 0));
    store.begin(&[(a, 4), (b, 2)]).unwrap();
    assert_eq!(store.num_available(), 0);
}

#[test]
fn prefix_cache_shares_registered_full_blocks() {
    let mut store = paged(6);
    let a = prompt(&mut store, 5, 6);
    step(&mut store, &[(&a, 0, 5)]);
    let hashes = [h(1), h(2), h(3)];
    assert_eq!(store.cache_blocks(a.id, &hashes).unwrap(), 2);
    assert_eq!(store.cache_blocks(a.id, &hashes).unwrap(), 0);
    assert_eq!(store.prefix_hit(&hashes), PrefixHit { blocks: 2, evictable: 0 });
    assert_eq!(store.prefix_hit(&[h(9), h(1)]), PrefixHit::default());
    let (b, len) = store.add_seq_cached(&[h(1), h(2), h(9)]).unwrap();
    let shared = store.blocks(a.id).unwrap()[..2].to_vec();
    assert_eq!((len, store.seq_len(b).unwrap(), store.blocks(b).unwrap()), (4, 4, &shared[..]));
    assert!(shared.iter().all(|&x| store.allocator().refs(x) == 2));
    let (c, none) = store.add_seq_cached(&[h(9)]).unwrap();
    assert_eq!((none, store.blocks(c).unwrap().len()), (0, 0));
    store.remove_seq(a.id).unwrap();
    store.remove_seq(b).unwrap();
    assert_eq!(store.prefix_hit(&hashes), PrefixHit { blocks: 2, evictable: 2 });
    assert_eq!(store.num_available(), 6);
    let (d, len) = store.add_seq_cached(&hashes).unwrap();
    assert_eq!((len, store.blocks(d).unwrap()), (4, &shared[..]));
    assert_eq!(store.prefix_hit(&hashes), PrefixHit { blocks: 2, evictable: 0 });
    store.reset_prefix_cache();
    assert_eq!(store.prefix_hit(&hashes), PrefixHit::default());
    assert_eq!(store.allocator().num_cached(), 0);
    assert_eq!(store.cache_blocks(d, &hashes).unwrap(), 2);
    assert!(invalid(store.cache_blocks(SeqId(99), &hashes)));
}

#[test]
fn truncating_into_a_shared_block_copies_it_and_into_a_private_block_uncaches_it() {
    let mut store = paged(6);
    let a = prompt(&mut store, 4, 7);
    step(&mut store, &[(&a, 0, 4)]);
    store.cache_blocks(a.id, &[h(1), h(2)]).unwrap();
    let (b, _) = store.add_seq_cached(&[h(1), h(2)]).unwrap();
    let shared = store.blocks(a.id).unwrap().to_vec();
    store.truncate(b, 3).unwrap();
    let copied = store.blocks(b).unwrap().to_vec();
    assert_eq!((copied[0], store.seq_len(b).unwrap()), (shared[0], 3));
    assert_ne!(copied[1], shared[1]);
    assert_eq!((store.allocator().refs(shared[1]), store.allocator().hash(copied[1])), (1, None));
    assert_eq!(store.prefix_hit(&[h(1), h(2)]).blocks, 2);
    store.truncate(a.id, 3).unwrap();
    assert_eq!((store.blocks(a.id).unwrap(), store.allocator().hash(shared[1])), (&shared[..], None));
    assert_eq!(store.prefix_hit(&[h(1), h(2)]).blocks, 1);
    step(&mut store, &[(&a, 3, 1)]);
    assert_eq!(store.cache_blocks(a.id, &[h(1), h(2)]).unwrap(), 1);
}

#[test]
fn copy_on_write_without_a_free_block_is_a_capacity_error() {
    let mut store = paged(2);
    let a = prompt(&mut store, 4, 8);
    step(&mut store, &[(&a, 0, 4)]);
    store.cache_blocks(a.id, &[h(1), h(2)]).unwrap();
    let (b, _) = store.add_seq_cached(&[h(1), h(2)]).unwrap();
    assert!(matches!(store.truncate(b, 3), Err(Error::Capacity(_))));
    assert_eq!((store.seq_len(b).unwrap(), store.num_available()), (4, 0));
}

#[test]
fn writing_into_a_shared_or_cached_block_is_invalid() {
    let mut store = paged(4);
    let a = prompt(&mut store, 4, 9);
    step(&mut store, &[(&a, 0, 3)]);
    let tail = store.blocks(a.id).unwrap()[1];
    store.allocator_mut().retain(tail).unwrap();
    assert!(invalid(store.begin(&[(a.id, 1)])));
    store.allocator_mut().release(tail).unwrap();
    store.allocator_mut().register(tail, h(5)).unwrap();
    assert!(invalid(store.begin(&[(a.id, 1)])));
    store.allocator_mut().unregister(tail).unwrap();
    step(&mut store, &[(&a, 3, 1)]);
    assert_eq!(store.seq_len(a.id).unwrap(), 4);
}

#[test]
fn cache_operations_during_an_open_step_are_invalid() {
    let mut store = paged(4);
    let s = store.add_seq();
    store.begin(&[(s, 2)]).unwrap();
    assert!(invalid(store.add_seq_cached(&[h(1)])) && invalid(store.cache_blocks(s, &[h(1)])));
}
