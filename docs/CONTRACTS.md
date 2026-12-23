# archon contracts

The executable form of every contract below is `crates/archon-conformance`
(plus doc comments in `crates/archon-core`). This file is the human-readable
index and the tolerance table.

## 1. Backend operator contract (`archon_core::Backend`)

A backend is a zero-sized marker type with an associated tensor handle. It
implements ~25 **primitives** (host transfer, `full`, `cast`, shape ops,
unary/binary/reduce, `matmul`, `gather`). **Fused operators** — `softmax`,
`linear`, `rms_norm`, `layer_norm`, `rope`, `sdpa`, `sdpa_backward`, `glu`,
`add_rms_norm`, `rms_norm_rope` — have default compositions over the primitives and may be
overridden by fast kernels. Each fused operator rounds where its composition
rounds:

- `glu(gate, up, act)` = `act(gate) * up`, the activation rounded to the
  dtype before the product (SwiGLU / GeGLU MLP core).
- `add_rms_norm(x, r, w, eps)` = `(s, rms_norm(s, w, eps))` with `s = x + r`
  rounded (the pre-norm residual seam; models carry the pending residual into
  the next norm instead of materializing it separately).
- `rms_norm_rope(x, w, eps, cos, sin)` = `rope(rms_norm(x, w, eps), cos, sin)`,
  the normalized value rounded in between (per-head q/k norm, applied to
  strided head views of a fused qkv projection).
- `rope` tables of another float dtype set the compute dtype: `x` is cast to
  it and the result cast back once (HF rotates vision q/k in f32).
- `linear` with a bias is one `addmm` on MLX (bias added in the GEMM
  epilogue); the composition rounds `x Wᵀ` before the add, which the §1
  table absorbs.

`eval(ts)` materializes lazy tensors; `async_eval(ts)` is a scheduling hint
(start the device work, do not wait) that never changes values — the text
tower issues it every 6 layers so the GPU runs while the rest of the step's
graph is built.

MLX kernels (`archon-mlx/src/fused.rs`, runtime-compiled MSL): elementwise
activations and `glu` (one pass, 32-bit index math), `rope` (any strides,
mixed-dtype tables), `add_rms_norm` (one threadgroup per row, f32 sum of
squares, `rsqrt(mean + eps)`, output `w * T(x * inv)` like `fast_rms_norm`)
and `rms_norm_rope` (one simdgroup per head row, D ≤ 512, reading strided
q/k views in place). Shapes outside a kernel's limits fall back to the
composition.

**Quantized operators** — `dequantize`, `quantized_matmul` (`x W^T`),
`quantized_gather` (embedding rows) — use MLX's affine layout
(`archon_core::QuantSpec`): `32 / bits` codes per u32 word, least significant
first, along the last axis; `value = scale * q + bias` per `group_size`
group. bits ∈ {2, 4, 8}, group ∈ {32, 64, 128}. Outputs are in the scales
dtype, rounded once; `quantized_matmul` requires `x` in the scales dtype. The
defaults dequantize then compose; MLX overrides them with its kernels. Cases
cover every float dtype × (4,64), (4,32), (8,64), (2,128) with the table below.

**Paged KV operators** (`archon_core::attention`) — `scatter_rows(dst, idx,
src)`: functional row update, `idx` i32 distinct and in range (the reference
checks; MLX trusts it — `PagedMeta` validates every write row it builds);
`paged_attention(q, k_pool, v_pool, &PagedMeta, scale)`: packed varlen causal
attention over block tables, row `i` of a sequence attending its first
`kv_len - q_len + i + 1` keys, softmax in f32, and **batch-invariant** (a
sequence's rows depend only on its own rows, keys and values). Defaults:
host scatter, and per-sequence gather + `sdpa` (`paged_attention_seq`, the
executable spec). The reference overrides both natively with `sdpa`'s
accumulation order, so paged == dense bit for bit there. MLX: `mlx::scatter`,
and a Metal decode kernel (`archon-mlx/src/paged_attention.metal`) for
sequences with `q_len <= 8` — split-KV: each row's keys are cut into
partitions of 256 keys (whole blocks), one threadgroup per (row, partition,
kv head) with simdgroups over a fixed block order, then a second kernel merges
the partitions in index order; the partition size depends only on the block
size, never on the batch — with longer chunks on gather + `fast_sdpa`; heads outside
D ∈ 32·{1..8}, Hq/Hkv ≤ 8, Hq/Hkv·D ≤ 1024 use the composition. Cases: two
scatters and six paged steps (decode / mixed / long / prefill / shared-pool
mixes, D ∈ {8..128}, shuffled blocks, garbage in unused rows) per float dtype.

**Attention backward** — `sdpa_backward(q, k, v, o, g, scale, mask)` →
`[dq, dk, dv]`, shaped and typed like `q, k, v`, accumulated in f32: the
gradient of `sdpa` for the output cotangent `g`, with `o` the forward output.
`Grad<B>` calls it for every `sdpa` rule. Default
(`attention::sdpa_backward_composed`): f32 probabilities recomputed in
≤ 256-row query blocks, a causal block multiplying only the keys it sees, the
FlashAttention-2 row term `rowsum(g ∘ o)` and the scale on `q`. MLX:
`Segments` masks and mixed dtypes use the composition; `None` / `Causal`
trace `fast::scaled_dot_product_attention` under `mlx_vjp`, so MLX's fused
forward also emits the log-sum-exp and its blocked Metal VJP runs (f32
scores, P / dS in the input dtype for the steel/NAX GEMMs, f32 accumulators,
key tiles above the causal diagonal skipped, GQA through a broadcast stride);
`o` is recomputed there, not read. Cases: six shapes per float dtype (small
heads under every mask; D 64 / 128 with more than 8 query rows, GQA, causal
with `L < S`), on `B` and `Composed<B>`, with the `sdpa_backward` row of the
table below (half-precision kernels may keep P / dS in the input dtype, as
FlashAttention-2 does); MLX adds training shapes (Hq 8 / Hkv 2 / D 128 /
L 300, and L 1100 or L 700 / S 1030 across its 1024-row tiles).

Conventions: row-major logical layout; NumPy broadcasting with equal dtypes;
reductions and softmax accumulate in ≥ f32; invalid shapes/dtypes return
`Err`, never panic. `sdpa` masks: `None`, `Causal` (bottom-right aligned:
query `i` of `L` sees key `j` of `S` iff `j + L <= S + i`), `Segments(cu)`
(block-diagonal over cumulative lengths, requires `L == S`). GQA by repeating
KV heads.

Checked by `backend::check_all::<B>()`: every case on `B` against
`archon-reference` with seeded random inputs, and every fused case again on
`Composed<B>` (`B`'s primitives + the default compositions).

| dtype | atol | rtol |
|---|---:|---:|
| f32 | 2e-5 | 2e-5 |
| f16 | 4e-3 | 2e-3 |
| bf16 | 3e-2 | 1.6e-2 |
| integer / bool | exact | exact |
| `sdpa_backward` f32 / f16 / bf16 | 1e-4 / 8e-3 / 6e-2 | 1e-4 / 4e-3 / 3e-2 |

## 2. Model contract (`archon_core::Model<B>`)

`spec` · `media_tokens(meta)` · `layout(tokens, media)` (host-side positions,
M-RoPE, placeholder spans) · `encode_media(inputs)` (batched encoder) ·
`forward(chunks, attn: &mut dyn AttentionStore<B>)` (packed multi-sequence
step). Models never own KV memory: each attention layer calls
`attn.attend(layer, q, k, v, scale)` with the step's packed rows (rope
applied) and gets causal attention over cached + new keys back; chunk `s`
must have `attn.query_lens()[s]` rows. The store decides the layout (§2c).
`forward_step(model, store, seqs, chunks)` wraps `begin` → `forward` →
`commit`, aborting on any error.

Checked by `model::check_fixture::<B>(dir)` against HF transformers golden
fixtures (`fixtures/<family>/`, sha256 manifest): layout == HF
`position_ids`/`rope_deltas`; media embeddings (+ DeepStack) == HF;
full-sequence logits == HF; the same logits from prefill + single-token
decode, from chunked prefill split inside media spans, and from packed steps
mixing prefill and decode of all cases — once on a `DenseStore` (`packed
batch`) and once on a `PagedStore` with block size 5 and a shuffled free list
(`paged batch`, then `paged blocks released`).

| comparison (f32 compute vs HF eager f32) | atol | rtol |
|---|---:|---:|
| media embeddings | 1e-4 | 1e-4 |
| logits | 1e-4 | 1e-4 |

Measured on tiny-qwen3-vl (M5 Pro): reference 1.1e-5, MLX 1.7e-5,
MLX primitives-only 1.5e-5 max |logit error|.

**Qwen2.5-Omni thinker** (`qwen2_5_omni`, text + image + video + audio in,
text out; talker / token2wav not loaded). Media items are images, videos
(grid `[t, h, w]` patches) and audio clips (grid `[mel_frames, 1, 1]`,
`(128, frames)` log-mel input; `media_tokens` = HF
`_get_feat_extract_output_lengths`). A video with its soundtrack
(`use_audio_in_video`) is two items, the video then its audio, and the
prompt says so (`<|vision_bos|><|audio_bos|><|VIDEO|>...`). Towers: Qwen2.5-VL
ViT (window attention, full attention at `fullatt_block_indexes`, window
permutation applied host-side), Whisper-style audio encoder attending within
`2 * n_window`-frame chunks, Qwen2 decoder with contiguous-section M-RoPE.
`layout` = HF `get_rope_index` (TMRoPE: video `t` and audio frames on one
`position_id_per_seconds` axis; video and soundtrack interleaved in
`seconds_per_chunk` chunks, every chunk starting from the shared video
start). HF quirk kept for parity: text after an interleaved video continues
from the max of the *last chunk* (often audio), which can be below the
sequence max, while generation (`rope_deltas`) continues from the sequence
max + 1 = `next_position`. The engine and the trainer therefore lay out the
prompt and append completions from `next_position` (§2f), which is HF
`generate`. Fixture `tiny-qwen2.5-omni`: text, image, audio, video,
video+audio (three chunkings, incl. a soundtrack longer than the video),
image+audio — 105 checks; reference logits 4.6e-6 / media 2.3e-6, MLX
6.7e-6 / 2.4e-6, positions exact.

**Real-checkpoint fixtures** (`fixtures/hf/`, gitignored, regenerated
locally) carry `MANIFEST.checkpoint` and reference a local HF snapshot instead
of copying weights; the fixture's `config.json` may truncate the text tower.
Same cases and checks as the tiny fixtures; the oracle is HF transformers
(f32, `gen_fixtures.py --checkpoint`) for bf16 checkpoints and mlx-vlm
(f32 scales, `gen_mlx_fixtures.py`) for mlx-community quantized ones — the
4-bit contract is "same weights, same numbers as mlx-vlm". Real weights
amplify summation-order noise on media-token rows: the HF oracle regenerated
with `sdpa` instead of `eager` attention moves media by 3.4e-4 and logits by
2.0e-3, so these use `FixtureTol::REAL_F32` (~10x that floor):

| comparison (real checkpoint, f32 compute) | atol | rtol |
|---|---:|---:|
| media embeddings | 3e-3 | 1e-3 |
| logits | 2e-2 | 1e-3 |

Besides the synthetic cases (random pixels, random decode ids), real
fixtures carry **request cases**: the image / two-image / video /
image+video chats of the processor fixture (§2b), i.e. real media at real
resolutions (84–185 prompt tokens), continued by the oracle's own 8-token
greedy decode. Two extra checks per request case:

- `<case>: request` — the prompt ids equal the processor fixture's HF
  `input_ids` for that chat, and every media item's grid and f32 pixel-value
  sha256 equal HF's (exact). With §2b this chains raw request → archon
  processor → model → logits end to end.
- `<case>: greedy` — archon's argmax at every decode step equals the oracle's
  token, except ties: steps where the oracle's own margin to the runner-up is
  within twice the logits tolerance (4 of 96 steps across the three fixtures;
  the rest have margins 0.1–20). A decode token the oracle's logits clearly do
  not pick fails the fixture itself.

| Qwen3-VL-4B fixture (MLX, M5 Pro) | max \|err\| | media rows (worst) | prefill-last / decode / packed | greedy |
|---|---:|---:|---:|---:|
| bf16 vs HF, 4 text layers | 3.8e-3 | synthetic `image` | ≤ 1.2e-4 | 32/32 |
| 4-bit vs mlx-vlm, 4 text layers | 1.3e-3 | synthetic `image` | ≤ 6.7e-5 | 32/32 |
| 4-bit vs mlx-vlm, all 36 layers | 1.3e-2 | `request_two_images` | ≤ 4.7e-4 | 32/32 |

Qwen2.5-Omni-3B (`gen_omni_fixtures.py --checkpoint <snapshot> --layers 4
--out fixtures/hf/qwen2.5-omni-3b-l4`; full vision and audio towers, f32 HF
eager): 5 synthetic cases + the processor fixture's image / audio /
video-with-soundtrack chats (747 prompt tokens, 12 s of audio), 120 checks
on MLX: media 4.0e-3 (`request_video_audio`, both towers), logits 1.3e-2
(same case; synthetic cases ≤ 9.0e-4), prefill-last / decode / packed
≤ 2.8e-4, greedy 24/24. That media error is the oracle's own: against the
same towers run in float64, HF f32 eager is off by 5.2e-3 (video) / 3.7e-3
(audio, one 2 s chunk; the others ≤ 7e-4) and MLX by 1.2e-3 / 2.9e-4. HF
eager vs HF sdpa alone differ by 7.7e-4 (media) / 1.8e-3 (logits).

The worst rows are always media-placeholder rows (whose logits are never
sampled), as isolated outliers: on the 36-layer two-image request one row
reaches 1.3e-2 and the next worst 4.5e-3, while every non-media row stays
≤ 1.5e-3 (|logit| ~30). mlx-vlm itself is shape-stable here (prompt-only vs
full-sequence forward: identical rows, ≤ 3.3e-3 on the video request), so this
is archon-vs-oracle summation order on near-cancelling media rows, consistent
with the `sdpa`-vs-`eager` floor above.

## 2a. Checkpoint dialects (`archon_core::WeightNaming`)

Models address weights by canonical HF names and layouts. A family supplies a
dialect per converter (`PrefixNaming`: prefix renames + per-tensor axis
permutations, `canonical = stored.permute(p)`); `archon_nn::Weights` applies
it on every load, and quantized siblings (`scales`, `biases`) follow the
`weight` rename. `Linear` / `Embedding` load quantized when `scales` sits next
to `weight`, inferring `QuantSpec` per tensor from shapes (mixed precision
needs no config). `archon_models::check_quantization` rejects
`quant_method` (AWQ/GPTQ) and non-affine `mode` at load. Qwen3-VL detects the
mlx-community dialect (`language_model.model.*`, `vision_tower.*`,
channels-last patch conv); `tests/reference.rs` loads the tiny fixture
rewritten into that dialect and must pass §2 unchanged. Qwen2.5-Omni reads
the thinker under `thinker.` in full checkpoints (unprefixed in thinker-only
ones) and never touches `talker.*` / `token2wav.*`.

## 2b. Request processor contract (`archon_models::Processor`)

`Processor::prepare(messages, opts, media) -> Prompt { text, ids, media }`
= family `MediaProcessor` (archon-media) + `ChatFormat` (archon-tokenizer:
`ChatTemplate` → `PromptExpander` → `Tokenizer`, plus a `ToolParser` for
outputs). Everything the engine consumes is **exact** against the HF
processor of the same checkpoint revision (`Qwen3VLProcessor`,
transformers 5.27) — no tolerance:

- **Images**: decode = PIL `convert("RGB")` (EXIF orientation applied, alpha
  composited over white with PIL's integer rounding, baseline JPEG decoded
  bit-exactly by `image`); `smart_resize` with Python `round` (ties to even:
  336x272 → 320x256, not 352x288); bicubic antialias resize matching the HF
  fast processor (torchvision, a = -0.75, the default) or slow processor
  (Pillow, a = -0.5; what mlx-vlm runs), selected by `ImageBackend`; then
  rescale/normalize/patchify in HF's f32 operation order. Pixel values are
  compared as sha256 of their f32 bytes, grid and shape exactly.
- **Videos** (Qwen3-VL): always the torchvision path; `fps` is required (HF
  falls back to 24 with a warning); frame indices = `torch.linspace(...).round()`
  (sampling) or all frames, padded to a multiple of `temporal_patch_size`;
  timestamps = mean of the first and last frame of each `temporal_patch_size`
  group, printed with Python `.1f` (ties to even on the binary value:
  0.25 → 0.2, 2.25 → 2.2).
- **Chat template**: minijinja with Python semantics where templates depend
  on them — `tojson` = HF's `json.dumps` (`", "`/`": "` separators, CPython float
  repr, non-ASCII kept, key order kept, `indent`/`sort_keys`/`ensure_ascii`
  kwargs), printing dicts/lists = Python `repr`, `raise_exception`,
  `strftime_now`, Python string methods. `add_generation_prompt`, `tools`,
  extra kwargs (`add_vision_id`, `enable_thinking`, ...) as HF.
- **Expansion**: as HF, `<|vision_start|><|video_pad|><|vision_end|>` collapses to
  the per-frame layout `<t seconds><|vision_start|>pads<|vision_end|>`; images get
  `grid.prod() / merge²` `<|image_pad|>`. archon **fails closed** where HF is
  lenient: a placeholder count, order or modality that does not match the
  media is an error (HF leaves unmatched placeholders as text).
- **Audio** (Qwen2.5-Omni, `archon_media::audio`): WAV decode (PCM 8/16/24/32,
  IEEE float 32/64, `WAVE_FORMAT_EXTENSIBLE`; channels averaged to mono),
  clips at another rate resampled to 16 kHz (`torchaudio` windowed-sinc
  defaults; fixtures are 16 kHz so parity does not depend on it), then HF
  `WhisperFeatureExtractor`: truncate/pad to `n_samples`, periodic Hann,
  reflect-padded centered STFT (`n_fft` 400, hop 160), power spectrum,
  Slaney mel filters (`norm="slaney"`), `log10(max(x, 1e-10))`,
  `max(x, max - 8)` with the max over the whole padded window, `(x + 4) / 4`,
  frames `ceil(len / hop)`. archon computes in f64, HF's torch path in f32:
  values within **1e-4** (measured 2.6e-5), frame count exact.
- **Videos** (Qwen2.5-Omni): the Qwen2-VL path — no timestamps, frame pixel
  range `128..768 * 28²` (the Omni processor's call-time `size`), 2 seconds
  per temporal patch (HF's default `fps = 2`). Frames above 2 fps are sampled
  to 2 fps, others kept (the `qwen-omni-utils` reader feeding HF).
- **Expansion** (Qwen2.5-Omni): `<|IMAGE|>` / `<|VIDEO|>` → `t*h*w / merge²`
  copies, `<|AUDIO|>` → one per encoder frame; a video followed by its
  soundtrack item → `<|audio_bos|>` + per chunk the video's then the audio's
  placeholders + `<|audio_eos|>` (HF `use_audio_in_video`). Media are matched
  in prompt order and fail closed. The template has no tool calls
  (`NoToolParser`).
- **Ids**: `tokenizers` 1.0 on the expanded text without added specials ==
  HF `input_ids`. At load, the placeholder/vision token ids in `config.json`
  must equal the tokenizer's (`load_processor` fails otherwise).

Checked by `processor::check_fixture(dir)` against `fixtures/processor/<name>`
(`tools/fixtures/gen_processor_fixtures.py`; inputs and expected frames are
lossless PNG, the tokenizer resolves from the manifest's checkpoint): one
check per stage so a failure names it — `image/<case>/<backend>`,
`video/<case>`, `chat/<case>/{rendered,expanded,ids}` (each stage fed HF's
previous output), and with the checkpoint present `registry/<family>`
(`load_processor` on the checkpoint) and `chat/<case>/prepared` (the full
`Processor::prepare`). Qwen3-VL-4B: 13 image + 5 video cases (tiny, wide,
rounding-tie and max-pixel sizes, EXIF, RGBA, grayscale, JPEG, both backends;
sampled and unsampled video, odd frame counts, per-frame pixel caps), 9 chats (system/list content, vision ids, tools, tool
images, multi-turn, special-token text) — 55 checks, all exact.
Qwen2.5-Omni-3B (`fixtures/processor/qwen2.5-omni`,
`gen_omni_fixtures.py --processor`; deterministic sine sweeps + noise stored
as WAV): 6 image + 3 video + 7 audio cases (< 1 s, non-multiple of hop,
stereo float, PCM24, silence, truncation, 12 s) and 7 chats (system, image,
audio, video, video with soundtrack, mixed with vision/audio ids,
multi-turn) — 45 checks, `audio/<case>` checks within 1e-4, the rest exact.

## 2c. KV stores (`archon_core::{AttentionStore, KvStore}`, `archon_nn::kv`)

`AttentionStore` is what a model sees during one step (`query_lens`,
`attend`); `KvStore: AttentionStore` is what the engine owns: `add_seq`,
`remove_seq`, `seq_len`, `truncate`, and the step protocol `begin(&[(seq, rows)])`
→ one `attend` per layer → `commit` | `abort`. A committed step appends each
sequence's rows; an aborted one leaves every committed token as before
`begin`. `begin` fails with `Error::Capacity` (store unchanged) when memory
is short — the engine's cue to preempt.

- `DenseStore`: per-sequence contiguous K/V, staged per layer, `sdpa` per
  sequence. The fixture/test store.
- `PagedStore`: per-layer pools `(num_blocks · block_size, Hkv, D)`
  preallocated from a `PagedConfig` (`for_model(spec, bs, blocks)`,
  `with_budget(bytes)`); `BlockAllocator` = LIFO free list + refcounts
  + prefix cache. `begin` allocates the blocks the step grows into
  and builds one `PagedMeta` for all layers; `attend` = `scatter_rows` of the
  new rows into both pools, then `paged_attention`. New rows are written past
  the committed length, so an aborted step only returns its new blocks.
- Prefix cache (vLLM APC style): the engine names each *full* block by a
  `BlockHash` (§2d) and registers it with `cache_blocks`; `add_seq_cached`
  starts a sequence on the longest cached run (`prefix_hit` reports it and how
  many of those blocks are evictable). A cached block whose last reference is
  released is parked as *evictable* (LRU by release time) and stays hit-able;
  `alloc` takes free blocks first, then evicts the least recently released.
  Writing into a shared block (`truncate` into it) copies it first
  (copy-on-write); a private cached block just leaves the cache.
  `reset_prefix_cache` forgets every entry (weight updates).

Checked by `kv::check_all::<B>()` (`archon parity --suite kv`): seeded random
schedules (28 steps, ≤ 5 live sequences: joins, prefill, chunked prefill and
decode packed together, 15% truncations, removals, 12% aborted steps) over
3 dtypes × 4 head layouts / block sizes (D 16–128, GQA 1–8, bs 4/5/16):

- `paged == dense`: every output; bit-exact on the reference (asserted by
  `tests/reference.rs`), within the §1 table elsewhere.
- `batch invariant`: a second paged store with another block assignment,
  stepping each sequence alone, gives bit-identical rows (EXACT on every
  backend).
- `capacity`: an oversized step fails with `Capacity` and changes nothing.
- `blocks released`: no block leaks across aborts and removals.
- `prefix sharing` / `prefix cache`: a sequence started on another's cached
  blocks, truncated into a shared block (copy-on-write) and extended, and the
  owner extended afterwards, all match dense replays; released cached blocks
  stay hit-able until filling the pool evicts them.

72 checks. Measured (M5 Pro): reference 0 everywhere; MLX `paged == dense`
≤ 7.2e-7 (f32), 2.1e-3 (f16), 1.6e-2 (bf16, one ulp at |v| ≤ 2; 1.95e-2 max
over the suite), batch invariance 0.

## 2d. Engine (`archon_engine::{Engine, EngineHandle}`)

`Engine<B>` is synchronous and owns a `PagedStore`, an encoder cache and the
request queue; `step()` runs one packed forward and returns the `Output`s
(`Token`, then exactly one `Finished { reason, usage }` or `Error`) of that
step. `EngineHandle::spawn(cfg, loader)` runs it on a dedicated thread (MLX
streams are per thread); `submit` returns a `RequestStream` (`recv().await`,
`blocking_recv`, `collect`, `abort`; dropping it before its last event aborts
the request). The engine depends only on `archon-core`'s `Model<B>` /
`KvStore<B>` traits, so a new family or backend needs no engine change.

- **Request**: prompt ids with placeholders already expanded, `MediaItem`s
  (input + content hash), `SamplingParams`, optional `cache_salt`, and
  `Weights` — `Policy` (base + the served adapter, default) or `Base` (the
  adapter is masked off for that request's rows only, via
  `archon_core::RowMasked`; a batch mixes both). A base request's prefix
  blocks are hashed apart from policy blocks (`chain_root(salt, weights)`)
  and its tokens report policy version 0.
  `add_request` rejects (with nothing queued) duplicate live ids, empty
  prompts, ids outside the vocabulary, bad sampling parameters, a layout that
  does not cover the prompt, and `prompt + max_tokens > max_model_len`
  (`max_model_len` ≤ the KV pool).
- **Scheduling** per step, within `max_batched_tokens` and `max_num_seqs`:
  decodes first, then running prefills, then admissions in arrival order.
  Prefill chunks may split media spans (`SequenceLayout::slice`); the media a
  chunk reaches is encoded in the same step, at most `max_encoder_tokens`
  embedding rows per step (a larger single item runs alone), deduplicated by
  content hash and served from the encoder cache (byte LRU) when present.
  Embeddings are dropped once the request's prefill passes its last span.
- **Preemption**: when a running request needs a block and none is
  available, the most recently admitted request is preempted (KV released,
  recomputed later from the front of the queue; its cached blocks usually
  survive and are hit on re-admission). A waiting request that cannot fit an
  empty engine fails with `Error::Capacity`.
- **Prefix cache**: `BlockHash` chain = sha256(parent, `cache_salt`, block
  token ids, and for every media span overlapping the block: the item's
  content hash, the span's in-block start, first embedding row and length).
  Equal placeholder ids with other pixels therefore never share KV past the
  first media token. Admission hits at most `(prompt − 1) / block_size`
  blocks (the last prompt token always runs to produce logits), and a request
  whose next block is being computed by a running request waits for it
  instead of duplicating it.
- **Sampling** (on the host, one rayon task per sampled row, after one
  logits readback): per request; greedy = lowest id among the maxima; otherwise
  logit bias → min_tokens masks → temperature / top-k / top-p / min-p, with
  the uniform drawn from Philox4x32-10 at `(seed, tokens generated)` — never
  from the batch slot — so a seeded request's tokens do not depend on which
  requests share its steps. Requests without a seed get one derived from the
  engine seed and their arrival index. Reported logprobs are
  `log_softmax(logits / T)` of the unmodified logits (T = 1 for greedy, or
  `LogprobMode::Raw`): the distribution a trainer recomputes.
  The model's media placeholder ids (`<|image_pad|>`, `<|video_pad|>`,
  `<|audio_pad|>`) are outside the action space: never sampled on any path
  (masked in the adjusted row; an unadjusted or greedy draw that lands on one
  is redrawn from the masked row with an independent Philox key — exact
  rejection sampling), while the reported logprob stays that of the unmasked
  distribution, like logit bias and min_tokens. A sampled placeholder would
  be read back as media by the trainer's and the next turn's layout.
- **Finish**: stop ids (included), eos unless `ignore_eos`, `max_tokens`, or
  `max_model_len`; KV is released at once. `abort(id)` (running or waiting)
  yields `Finished { reason: Abort }` and nothing after it; a failed forward
  fails every request in that step and releases their KV.

Checked by `engine::check_fixture::<B>(dir, &Settings)` (`archon parity
--suite engine`) on each model fixture's prompts with their real media.
The oracle is a solo greedy decode on a `DenseStore` (one prefill, then one
token per step); with block size 4, the engine must reproduce every request's
tokens and logprobs in these scenarios:

| scenario | stresses |
|---|---|
| `solo` | one request, pool exactly its size |
| `concurrent` | staggered arrivals, waiting queue, 16-token step budget (chunks split media spans and run beside decodes), 8-row encoder budget (media deferred) |
| `preempt` | pool = largest request + 1 block, with and without prefix cache; must preempt |
| `prefix` | repeats hit `(len − 1) / bs` blocks; same ids with other pixels hit nothing past the media start and match their own oracle |
| `group` | 4 identical media requests: one encode (via prefix cache, or in-step dedup with caches off) and 3 prefix hits |
| `abort` | abort mid-prefill, mid-decode and while waiting; no events after; survivor unaffected |
| `sampling` | (exact only) seeded top-k/top-p requests: identical tokens and logprobs solo and concurrent |

plus `kv released` after every scenario (no referenced block, nothing
running or waiting). On batch-invariant backends (the reference) everything is
bit-exact; elsewhere a token may differ only where the oracle's top-2 margin
is within twice the fixture's logits tolerance (the comparison stops there)
and logprobs are within twice that tolerance.

Measured (M5 Pro): tiny fixture — reference 78 checks, all exact; MLX 72
checks, max 2.7e-6. Real checkpoints (MLX, 9 cases incl. full-size
processor requests, 112 checks): `qwen3-vl-4b-l4` 1.6e-5,
`qwen3-vl-4b-4bit-l4` 1.1e-5, `qwen3-vl-4b-4bit-full` (all 36 layers)
4.0e-5, no token flips.

## 2e. Serving (`archon-server`, `archon serve`)

One `EngineHandle` behind axum: `POST /v1/chat/completions` (OpenAI, plus
vLLM's `top_k`, `min_p`, `min_tokens`, `stop_token_ids`, `ignore_eos`,
`return_token_ids`, `skip_special_tokens`, `include_stop_str_in_output`,
`continue_final_message`, `chat_template_kwargs`, `cache_salt`),
`POST /v1/messages` and `/v1/messages/count_tokens` (Anthropic),
`/v1/models`, `/tokenize`, `/detokenize`, and the open `/health`, `/version`,
`/metrics`. Both APIs map onto one template-form conversation and one text
pipeline (`generate.rs`), so they agree token for token.

- **Prompt**: the processor's ids for the conversation (§2b) — `/tokenize`
  and `prompt_token_ids` return exactly what the engine runs.
- **Output** per token: `Detokenizer` → `StopMatcher` → `ToolCallSplitter`
  (hermes). Stop ids and eos end the text without entering it (unless
  `include_stop_str_in_output`); a stop string aborts the engine request and
  tokens produced after the match are not reported. `n` choices use
  `seed + i`. Streaming and non-streaming fold the same pieces.
- **Accounting (fail closed, 500 on violation)**: engine `prompt_tokens` ==
  prompt length; reported `completion_tokens` == tokens reported to the
  client (`token_ids`, logprob entries); a `Stop(t)` finish ends with `t`;
  every logprob finite and ≤ 0.
- **Rejected with 400, never ignored**: presence/frequency/repetition
  penalties, non-text `response_format`, guided decoding, forced tool choice
  (`required`, a named function, Anthropic `any`/`tool`), server tools,
  `best_of`/beam search, `echo`, audio output, non-WAV audio, video files
  (frames are accepted: `{"type": "video", "video": [urls], "fps"}`),
  `top_logprobs` without `logprobs`, `max_tokens` beyond the model length.
  Media a model has no tower for (audio on Qwen3-VL) fail in the processor
  (§2b), also 400.
- **Audio** (OpenAI dialect): `{"type": "input_audio", "input_audio":
  {"data": base64, "format": "wav"}}` or vLLM's `{"type": "audio_url",
  "audio_url": {"url"}}`; a frame-list video takes its soundtrack as
  `"audio": <WAV url>` (Qwen2.5-Omni `use_audio_in_video`: the video item
  carries the clip, the processor interleaves it, §2b). WAV decoding is
  `archon_media::decode_wav` (§2b).
- **Media policy**: `data:` URLs always; local paths only under
  `--allowed-local-media-path` (after resolving symlinks); http(s) only with
  `--allow-remote-media`; every item size-capped (32 MiB) and decoded off the
  async runtime.
- **Lifecycle**: a client that disconnects aborts its requests (their KV is
  released). Each completed generation is offered to an `InteractionSink`
  (prompt ids, media, output tokens with logprobs and policy versions, the
  resolved temperature and the request's `Tags`) — the RL runtime's
  recording hook.
- **Request headers** (`archon_server::Tags`, both dialects):
  `x-archon-episode: <id>` (≤ 128 visible ASCII bytes, else ignored) groups
  requests into one episode; `x-archon-adapter: base | policy` runs the
  request on the base weights alone (e.g. a UI-grounding call that the LoRA
  must not steer) or on the policy; `x-archon-record: 0 | 1` opts a request
  out of training. Unknown values of the last two are 400.
- **Extra routes**: `router_with(state, extra)` / `serve_with` mount more
  routes (the agent RL API, §2j) behind the same auth.
- **Auth**: with `--api-key`, API routes need `Authorization: Bearer` or
  `x-api-key` (compared in constant time); errors use the route's dialect.

Checked by `crates/archon-server/tests/server.rs` (real HTTP, reference
backend, tiny fixture): prompt ids == processor ids and output ids /
logprobs == a direct engine run; stream == non-stream (`n` = 2, sampled);
seeded choices reproducible and choice `i` == the single request with
`seed + i`; stop ids / strings (both modes); Anthropic stream and non-stream
== the OpenAI form; 16 fail-closed cases (incl. a valid WAV sent to
Qwen3-VL); auth; disconnect frees the engine; the sink sees exactly the
served tokens and logprobs; on tiny-qwen2.5-omni, an `input_audio` clip plus
a frame-list video with a WAV soundtrack give the processor's ids (three
media items) and exactly the engine's tokens and logprobs.

## 2f. Training (`archon_train`)

`Grad<B>` is itself a `Backend` (reverse-mode tape over any `B`), so the
model code that serves also trains; `Trainer<B>` checkpoints at layer
boundaries, recomputes each layer under a fresh tape in the backward, and
fuses the LM head with the loss in `head_rows` chunks.

- **Forward**: `Grad<B>` == `B` on the operator suite (`grad + composed(grad)`,
  589 checks), so wrapping a backend in `Grad` never changes a value.
- **Backward rules** (`grad::check_ops`, 182 checks): every differentiable
  operator against a Richardson-extrapolated central difference of the
  reference in f64, `|analytic - numeric| <= 2e-3 * scale + noise + 1e-6`
  (`scale` = the gradient's magnitude, `noise` = f32 output rounding / step).
  Includes multi-block causal SDPA (300 rows, 310 keys).
- **Refusal**: ops whose inputs cannot carry a gradient (quantized weights,
  rotary tables, paged attention, `scatter_rows`, `dequantize`,
  `quantized_gather`, `glu` with an activation without a rule) error at record
  time when one of those inputs is tracked, never silently return zero.
- **LoRA gradients** (`grad::check_model`, per fixture): the trainer's
  gradient of the full RL loss through a model fixture (text, image,
  two images, video, image+video) against finite differences along random
  directions, `<= 1e-2 * scale + 1e-5`; packing invariance — one sequence per
  micro-batch and 3-row head chunks give the same gradients within
  `1e-6 + 1e-4 * max|g|` and the same loss within `1e-6` relative.
- **Layout**: the trainer lays out the prompt with the model and appends the
  completion as text from the prompt's `next_position`, exactly where the
  engine sampled it (they differ from a full-sequence layout after a
  Qwen2.5-Omni interleaved video, §2).
- **On-policy exactness** (`train::check_fixture`): for the same adapter and
  policy version, the trainer's temperature-scaled full-vocabulary logprob of
  each sampled token equals the engine's behavior logprob — **bit for bit** on
  batch-invariant backends (reference: max err 0 on all five fixture cases),
  within `2e-3` otherwise (MLX measured 6e-6). Every sampled token carries
  the policy version that produced it; a step on its own samples has
  behavior drift 0 and importance ratio exactly 1 (reference).
- **Partial rollout**: `Engine::set_adapter(adapter, version)` mid-request
  requeues running sequences for recompute; tokens before the swap carry the
  old version and match the old adapter's logprobs, tokens after carry the
  new one and match the new adapter's (both spans non-empty, swap at the cut).
- **Base requests**: with an adapter served, a batch mixing `Weights::Policy`
  and `Weights::Base` requests (two rounds, positions swapped) gives each
  request the logprobs the trainer recomputes under its own weights (the
  adapter, or a zero-delta LoRA = the base) and version stamps of the
  adapter's version or 0.
- **Learning**: three GRPO steps on a group with rewards `[1, 0, 0, 0]` raise
  the rewarded completion's logprob and lower the others'; loss and gradient
  norm stay finite.
- **Adapters**: `Trainer::save` writes PEFT (`adapter_model.safetensors` +
  `adapter_config.json`) that `Lora::load_peft` reads back exactly with its
  version; `set_adapter` refuses an adapter whose site list differs from the
  model's and keeps the current version.
- **Jobs**: `EngineHandle::job` runs a closure on the engine thread between
  steps (the trainer's GPU work interleaves with serving); a job typed for
  another backend fails instead of running.

## 2g. RL runtime (`archon_rl`)

One process: rollouts are tasks on the tokio runtime talking to the engine
in-process; the trainer's micro-batches run as **idle jobs** on the engine
thread (between engine steps, only when no request is runnable — inference
first), then gradients + AdamW + the adapter swap as one job. Requests in
flight across a swap continue under the new version (partial rollout).

- **Trajectory**: tokens, loss mask, behavior logprob and the policy version
  of every sampled token, media by content hash, reward, finish. Stored
  append-only as `trajectories.jsonl` + content-addressed `media/`; replay
  (`load_trajectories`) gives the same training samples.
- **Staleness capacity** (AReaL): a group starts only while
  `consumed + pending < (steps done + η + 1) · groups_per_step`,
  `inflight < max_inflight` and fewer than `steps · groups_per_step` groups
  have started. **Off-policy filter** at consumption (v0.2's contract): a
  group whose oldest token version is older than `version − η` is discarded
  whole; groups train in index order.
- **Truncation**: `ZeroReward` (default) — a length-finished trajectory
  trains with reward 0; `Keep`.
- **Rewards** of in-process environments are computed from the decoded
  completion (`NumberMatch`, `ChoiceMatch` on the last `<answer>` tag) or
  the game, never reported by the model's output. An external agent posts
  rewards to the agent API (§2j), a trusted client behind `--api-key`.
- **Group prompts** (`Tasks::group(i, n)`): the `n` prompts of one
  advantage group, each with its own reference answer; default `n` copies
  of `get(i)`. `SingleTurn` samples, rewards and stores each with its own
  prompt, media and answer; a group of the wrong size is an error. Tasks
  override it to vary the presentation within a group (multiple-choice
  option rotation, §2i).
- **Multi-turn** (`EpisodeBuilder`, `EpisodeRecorder` as the server's
  `InteractionSink`): a turn whose prompt extends the previous turn's prompt +
  completion continues the same sequence (the extension is environment
  output, mask 0); otherwise it starts a new segment. Every segment gets the
  episode's reward.

`rl::check_fixture` (`archon parity --suite rl`, tiny fixture with image /
video tasks, toy reward = fraction of even token ids):

| check | contract |
|---|---|
| buffer | η = 0 / 2 filter on hand-built groups |
| truncation | `ZeroReward` zeroes only `Length` finishes; `Keep` keeps all |
| replay | 64 stored trajectories (with media) reload to identical samples |
| sync versions | η = 0: every trained token's version == the step |
| sync drift | η = 0: per-step max \|behavior − trainer\| logprob 0 (exact backends), ≤ 2e-3 otherwise (MLX 5.7e-6) |
| learning | toy reward, second half of 8 steps > first half (reference 0.729 → 0.917) |
| reproducible | exact backends: same seed → byte-identical `trajectories.jsonl`, `media/` and adapter |
| async | η = 1: lag ≤ 1, some group with lag ≥ 1, versions monotone within a trajectory, nothing discarded |

`crates/archon-rl/tests/recorder.rs` drives two-turn episodes through the
real HTTP server and checks the recorded trajectories against the served
tokens. On the real 4-bit Qwen3-VL-4B with bf16 activations, MLX's
shape-dependent kernels give behavior drift MAE 0.010–0.019 per step (max
0.5–2.2 on rare low-probability tokens, flat over 30 CLEVR steps, ratio mean
within 1 ± 1.2e-3) — bit-exactness on MLX is the deferred exact mode (§5).

## 2h. Game agent (`agent/battlegrounds/mini-skydive`)

The game logic (Power.log parser, legal-action menu, rewards, simulator,
executor geometry) does not depend on archon; the agent drives a
`Game` (`observe` → `act` → `placement`) through the engine in process.

- **Decision points**: `ReplayGame` and `LiveGame` share `DecisionPoints` —
  stop when the parser is at block depth 0, the next line is not a
  continuation (`tag=` / `Entities[i]=`), the state is actionable (recruit
  phase with a hero, or a pending discover) and its `recruiting_state_key`
  differs from the previous stop. A live game checks after the log has been
  quiet for `quiet` (250 ms), so for the same log the live decisions equal
  the replay's, however the writes are split (tested with bursts cut
  mid-line).
- **Decisions**: one sampled completion per decision, seed
  `mix(match seed, i, 0)`; `<action>N</action>` naming a legal action id is
  the only accepted output — anything else falls back to END_TURN and is
  marked invalid (v0.2's penalty). Model output is parsed, never executed.
- **Rewards** (v0.2 `reward.py`): placement reward +1 … −1, γ = 0.95
  discounted step returns, combat HP deltas, wasted gold, invalid penalty;
  computed in process from the game, never reported by the agent. Combat
  results a live game learns after the step that ended the turn override
  that step's delta.
- **Groups**: one rollout = `games_per_group` matches of one seed; every
  decision is a trajectory with group id = turn bucket
  (`bg:early|mid|late`), so returns normalize within a bucket across the
  update's matches (v0.2 `build_turn_group_ids`).
- **Live**: a match whose log goes quiet for `deadman` (180 s) after it
  started is abandoned (no placement, not trained). `live --train` uses
  η = 0: the update runs between matches, so no training job delays a live
  decision. The pointer executor stops a batch when the user moves the
  mouse; `--dry-run` records commands only. See `docs/THREAT_MODEL.md`.

## 2i. Full-modal tasks (`agent/omni`)

AV-QA multiple choice for Qwen2.5-Omni; the task is a pure function of
`(kind, seed, SynthConfig)` (SplitMix64, no files, no network).

- **Families**: `count` — 1–5 beeps of one pitch in noise (audio);
  `pitch` — three 0.4 s tones, distinct pitches ≥ 4 semitones apart, one
  clip in six repeats one pitch ("all three are the same"; audio); `sync` —
  a video of three solid colors in `segment_seconds` (2 s) segments at
  2 fps with one 0.3 s beep on its soundtrack, clear of segment edges:
  which color is on screen at the beep. Four options in seeded order; the
  `sync` distractor set includes a color that is never shown.
- **Modalities**: `sync` needs both streams in time — each segment is one
  TMRoPE chunk (448x224 = the Omni video minimum, 128 tokens per temporal
  patch), so the beep's audio tokens sit next to its color's video tokens.
- **Labels are re-derived**: `tests/tasks.rs` recovers every answer from
  the signal alone (burst count of the envelope, per-tone frequency, the
  beep's segment) and checks it against the generated letter for 240 seeds
  per family, along with determinism, distinct options, answer-letter
  balance and the one never-shown `sync` color.
- **Splits**: train seeds count from 0, test seeds from 1 000 000; task `i`
  is `kinds[i % kinds.len()]`.
- **Prompts**: rendered by the checkpoint's own processor (§2b; a video's
  soundtrack is interleaved, `use_audio_in_video`), so engine prompts equal
  the served ones for the same messages.
- **Reward**: `ChoiceMatch` — 1 when the last `<answer>X</answer>` names
  the correct letter, else 0; truncated completions get 0. Computed in
  process; per-family eval reports `<kind>/correct`, `<kind>/formatted`
  and the letter distribution `<kind>/pick_A..D` (`ChoiceWithPicks`).
- **Option rotation** (training default; `--fixed-options` turns it off):
  `AvQaTasks::group` gives sample `j` of a group the options rotated left
  by `j mod 4` with the answer letter recomputed, sharing one rendering of
  the media (same content hashes, so the encode cache dedupes them). With
  4 samples per group every letter is correct exactly once, so a policy
  that always answers one letter is right once per group and the
  advantages its letter collects sum to zero: a positional prior earns no
  net gradient, only choices that follow the option text do. Eval and `gen`
  use the seeded order. Without it, GRPO on this task first learned the
  format and then collapsed onto `A`: once most samples say `A`, a group
  whose answer is not `A` is all wrong and has zero advantage (no push
  against `A`), while a group whose answer is `A` keeps rewarding it
  (bench `M5`).

## 2j. Agent RL API (`archon_rl::AgentApi`, `archon serve --train`)

Online RL for an agent in any language (`agent/`) that talks to archon only
through the OpenAI / Anthropic endpoints: the agent plays, archon records
what it served, the agent posts rewards, archon trains and hot-swaps the
adapter in the same process (no restart, no weight upload).

- **Recording** (`EpisodeRecorder`, `RecorderConfig`): a served generation
  opens or extends an episode — keyed by `x-archon-episode`, or, untagged,
  by its response id (`chatcmpl-…` / `msg_…`). Skipped (and counted):
  `x-archon-adapter: base`, `x-archon-record: 0`, and a temperature other
  than the training temperature (`--train-temperature`, within 1e-6;
  greedy reports 0), since behavior logprobs are `log_softmax(logits / T)`
  and the trainer recomputes them at that `T`. At most
  `--max-open-episodes` stay open; the oldest is evicted (each holds its
  media until it closes).
- `POST /v1/rl/groups` `{task?, episodes: [{id, reward, group?,
  advantage?}]}` closes the episodes and queues all their trajectories as
  one buffer group; `group` names the advantage group inside a step
  (default: one per submission), `advantage` replaces the group-normalized
  reward and is all or none, fixed for the run by its first submission.
  Answers `{trajectories, missing, version}`: `missing` lists ids with
  nothing recorded (unknown, evicted, base, opted out, other temperature).
  Rejected with 400 before anything is consumed: duplicate ids, non-finite
  rewards or advantages, advantages on some episodes only or against the
  run's mode. The call blocks while `--max-queued-groups` groups wait
  (backpressure: clients need a long timeout); the episodes are closed
  before it blocks, so a client that gives up then loses them.
- `POST /v1/rl/discard` `{ids}` drops open episodes (e.g. an abandoned
  match); `GET /v1/rl/status`: policy version, steps, last step metrics,
  queue length, open episodes, recorder and submission counters.
- **Training**: `AgentApi` is the runner's `Environment` — each rollout is
  the next submitted group — so the staleness gate (η =
  `--max-offpolicyness`) and the off-policy filter apply as in §2g; a group
  is stamped with the versions of the tokens it was sampled at, not its
  submission time. `--train-max-wait-s` bounds how long a step waits for an
  idle engine under a busy agent. `--steps 0` trains until Ctrl-C; the
  current step finishes, the adapter is saved (`<out>/adapter`, every
  `--save-every` steps too) and submissions then fail with 503.
  `--resume` continues `<out>/adapter` at its saved version;
  `--init-adapter DIR` starts from a PEFT adapter at version 0.

Checked by `crates/archon-rl/tests/agent.rs` (real HTTP, reference backend):
recorder filters and counters, discard, the 400 cases, `missing`, two
policy updates driven by posted rewards and the status that reports them;
an open-ended run stopped after one step saves its adapter, and blocked and
new submissions get 503.

## 3. MLX precision policy

MLX ≥ 0.33 runs float32 matmuls in TF32 on Neural-Accelerator (NAX) GPUs by
default (`MLX_ENABLE_TF32=1`); on M5 this gives ~2e-3 error on f32 GEMMs,
which violates §1. archon-mlx sets it to 0 at initialization through the
archon mlx-c extension (`archon_mlx_config_update`). `set_tf32(true)` is
reserved for `--mode fast`; `crates/archon-mlx/tests/tf32.rs` proves the
suite detects TF32 on NAX hardware.

| M5 Pro, 4096³ GEMM | TFLOP/s |
|---|---:|
| bf16 | 24.3 |
| f32 | 5.9 |
| f32 + TF32 | 18.7 |

## 4. Flaws

`crates/archon-conformance/tests/flaws.rs` injects known bugs into the
reference backend (no causal mask, segments ignored, RoPE without rotation,
bf16 truncation instead of rounding, `glu` with gate and up swapped,
`add_rms_norm` normalizing the stale input, `rms_norm_rope` without the norm weight, 4-bit codes unpacked most-significant
first, top-left instead of bottom-right paged causal mask, `scatter_rows`
off by one row, batch-size-dependent paged numerics — caught by the kv
suite's `batch invariant` check although `paged == dense` stays in
tolerance), the model (collapsed M-RoPE, no DeepStack, cross-frame vision
attention, ...; Qwen2.5-Omni: window attention in every vision block, and
through `archon_models::flaws::ModelFlaw` (feature `flaws`) an audio encoder
without the chunk mask and TMRoPE chunks laid out sequentially instead of
interleaved), the processor through `processor::Subject` (Pillow kernel
on torchvision cases, resize without antialias, half-up `smart_resize`,
first-frame video timestamps, compact `tojson`, unexpanded video wrapper,
log-mel without the `max - 8` clamp) and
the engine through `EngineConfig::flaw` (feature `flaws`: block hashes that
skip media content, a sampler stream keyed by batch slot, preemption that
leaks its blocks) plus a batch-variant backend served in exact mode, and the
autodiff rules through `archon_train::grad::GradFlaw` (feature `flaws`:
RMSNorm backward without the mean term, rotary backward with the forward
rotation, SDPA backward without the softmax row term, matmul right-operand
gradient without the transpose) and the RL runtime through
`archon_rl::flaws::RlFlaw` (a buffer without the staleness filter, truncated
trajectories that keep their reward); each must make a suite fail on the
check that names it.

## 5. Planned (later milestones)

- **Exact mode on MLX (deferred past M6)**: batch-invariant qmm / attention
  / norm kernels shared by the engine and the training forward, so the §2f
  on-policy equality holds bit for bit on MLX too (today: reference). MLX
  picks kernels by shape, so this means owning every kernel on the token
  path. Across the M3–M5 RL runs the MLX drift stayed flat (behavior vs
  trainer MAE 0.005–0.034 per step, importance ratio 1 ± 5e-3) and the
  ratio corrects it.
- **Qwen3-Omni-30B-A3B (stretch)**: MoE thinker (`gather_qmm` routing,
  AuT audio encoder at 12.5 Hz). Not implemented: 4-bit weights alone are
  ~17 GB, so on the 24 GB development machine it is inference-only at best;
  it would be a new `archon-models` family behind the same `Family` /
  `Processor` interfaces and §2 fixtures.
