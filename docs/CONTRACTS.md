# archon contracts

The executable form of every contract below is `crates/archon-conformance`
(plus doc comments in `crates/archon-core`). This file is the human-readable
index and the tolerance table.

## 1. Backend operator contract (`archon_core::Backend`)

A backend is a zero-sized marker type with an associated tensor handle. It
implements ~25 **primitives** (host transfer, `full`, `cast`, shape ops,
unary/binary/reduce, `matmul`, `gather`). **Fused operators** — `softmax`,
`linear`, `rms_norm`, `layer_norm`, `rope`, `sdpa` — have default compositions
over the primitives and may be overridden by fast kernels.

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

## 2. Model contract (`archon_core::Model<B>`)

`spec` · `media_tokens(meta)` · `layout(tokens, media)` (host-side positions,
M-RoPE, placeholder spans) · `encode_media(inputs)` (batched encoder) ·
`forward(chunks, caches)` (packed multi-sequence step; each cache is staged
per layer and committed only if the whole step succeeds).

Checked by `model::check_fixture::<B>(dir)` against HF transformers golden
fixtures (`fixtures/<family>/`, sha256 manifest): layout == HF
`position_ids`/`rope_deltas`; media embeddings (+ DeepStack) == HF;
full-sequence logits == HF; the same logits from prefill + single-token
decode, from chunked prefill split inside media spans, and from packed steps
mixing prefill and decode of all cases.

| comparison (f32 compute vs HF eager f32) | atol | rtol |
|---|---:|---:|
| media embeddings | 1e-4 | 1e-4 |
| logits | 1e-4 | 1e-4 |

Measured on tiny-qwen3-vl (M5 Pro): reference 1.1e-5, MLX 1.7e-5,
MLX primitives-only 1.5e-5 max |logit error|.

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
bf16 truncation instead of rounding); each must make a suite fail.

## 5. Planned (later milestones)

- **On-policy exactness (M2)**: in exact mode, the training forward's
  logprobs equal the sampler's behavior logprobs bit for bit for the same
  policy version (batch-invariant kernels, shared reduction order).
- **Proxy contract (M1)**: prompt ids == chat-template ids, output ids ==
  logprob ids, usage counts aligned, fail closed.
- **RL contract (M3)**: loss / advantage / truncation / version-filter cases
  ported from v0.2.
- **Reproducibility**: exact mode, same seed → byte-identical trajectories.
