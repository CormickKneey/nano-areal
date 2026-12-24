# AGENTS.md — nano-areal v0.3 (archon)

archon: a single-process train+infer multimodal RL runtime in Rust for Apple silicon (M4/M5, `aarch64-apple-darwin`),
Qwen3-VL and Qwen2.5-Omni on MLX. v0.2 (Python) is at tag `v0.2`.

## Layout

```
crates/archon-core         Backend / Model / AttentionStore / KvStore / Adapter / WeightSource / WeightNaming contracts, PagedMeta, QuantSpec, Tensor<B>
crates/archon-reference    CPU oracle backend (f64 accumulation)
crates/archon-mlx-sys      vendored MLX + mlx-c (cmake) + bindgen; ext/ = our mlx-c extension
crates/archon-mlx          MLX backend (`Mlx: Backend`), device/memory/TF32, Metal kernels (*.metal)
crates/archon-nn           generic layers (Linear, RmsNorm, LayerNorm, Embedding; dense or quantized), DenseStore, PagedStore + BlockAllocator
crates/archon-media        image decode, HF-exact resize, Qwen-VL patchify + video sampling, audio (WAV, resample, log-mel)
crates/archon-tokenizer    tokenizers + minijinja chat templates (Python semantics), PromptExpander, ChatFormat, ToolParser (hermes)
crates/archon-models       model families (qwen3_vl, qwen2_5_omni): `Family` + `families!` registry by HF model_type
crates/archon-engine       continuous batching, chunked prefill incl. media, preemption, prefix cache, encoder cache, Philox sampler, EngineHandle
crates/archon-train        Grad<B> autodiff backend, LoRA (PEFT), GRPO-family losses, AdamW, Trainer
crates/archon-rl           trajectories, buffer, staleness, runner, EpisodeRecorder, AgentApi (/v1/rl/*)
crates/archon-server       axum OpenAI (/v1/chat/completions) + Anthropic (/v1/messages) over EngineHandle
crates/archon-conformance  backend / kv / model / engine / processor / grad / train / rl suites + tests/flaws.rs
crates/archon-bench        serving load generator, image corpus, memory sampler, performance gate
crates/archon-cli          `archon` binary: probe | parity | bench (serve | engine | train | table | gate) | serve [--train] | rl
agent/                     agents (any language) using archon only through HTTP or its public in-process API:
                           battlegrounds/mini-skydive (Rust), battlegrounds/python (Python), omni (Rust)
formal/                    AnTT specs + proofs of the module abstractions; vectors/ = generated spec test vectors
fixtures/                  HF golden fixtures (tiny random configs) + MANIFEST.json sha256; hf/ (gitignored) real checkpoints; processor/
bench/results/<milestone>/ committed `archon bench` reports
tools/                     check_rules.py, setup_antt.sh, formal/gen_vectors.py, fixtures/gen_*.py (the only Python outside agent/)
third_party/               git submodules: mlx, mlx-c, rattle (AnTT; `update = none`, installed by tools/setup_antt.sh)
```

## Commands

| `make` target | runs |
|---|---|
| `setup` | submodules, `tools/setup_antt.sh` |
| `build` / `release` | `cargo build --workspace` / release `archon`, `mini-skydive`, `omni-rl` + `codesign` |
| `test` / `spec` | `cargo test --workspace` / only `tests/spec.rs` |
| `clippy` / `fmt` / `fmt-check` | `cargo clippy --workspace --all-targets -- -D warnings` / `cargo fmt --all` / `--check` |
| `rules` | `python3 tools/check_rules.py` |
| `formal` | `antt check formal/src`, `tools/formal/gen_vectors.py`, `git diff --exit-code formal/vectors` |
| `parity` / `parity-exact` | `archon parity --backend mlx` / `archon parity --backend reference --suite engine` |
| `py-test` | Python agent venv, `pytest -q`, `ruff check .` |
| `check` | `rules fmt-check clippy test formal parity parity-exact py-test` |
| `probe` / `serve` / `serve-train` | `archon probe --gemm --bandwidth` / `archon serve` (`MODEL=`, `PORT=`) / with `--train` |
| `bench` | `archon bench serve` on the fixed corpus against `PORT` → `REPORT=` (`PID=` defaults to the newest `archon serve`) |
| `gate` / `gate-strict` | `archon bench gate $(REPORT) --baseline $(BASELINE)` (default `bench/results/m0/*.json`): warn / fail |
| `fixtures` | `uv run tools/fixtures/gen_fixtures.py --out fixtures` |

```sh
cargo run --release -p archon-cli -- parity --suite processor -v
cargo run --release -p archon-cli -- parity --suite engine --max-new 32
cargo run --release -p archon-cli -- parity --suite model --fixture fixtures/hf/qwen3-vl-4b-4bit-l4
cargo run --release -p archon-cli -- bench table bench/results/<milestone>/*.json
uv run tools/fixtures/gen_processor_fixtures.py --checkpoint <hf snapshot> --out fixtures/processor/qwen3-vl
uv run tools/fixtures/gen_fixtures.py --checkpoint <hf snapshot> --layers 4 --out fixtures/hf/qwen3-vl-4b-l4
~/.cache/nano-areal-bench/venv-mlxvlm/bin/python tools/fixtures/gen_mlx_fixtures.py \
    --checkpoint <mlx-community snapshot> --layers 4 --out fixtures/hf/qwen3-vl-4b-4bit-l4
```

- `failed to auto-clean cache data ... Permission denied` from cargo is environment noise.
- A fresh binary killed at launch (`Killed: 9`): `codesign -f -s - <binary>`.
- `tools/setup_antt.sh` builds AnTT with its pinned nightly (minutes, ~6 GB peak); on macOS antt runs without its cache.
- Run the reference backend on tiny fixtures only; validate `fixtures/hf/*` with `--backend mlx`.

## Gates

Every change passes the four hard gates (`make check`) and reports the soft one:

1. **Rules**: `make rules` exits 0.
2. **Correctness**: `make formal`: `antt check formal/src` exits 0 (no holes, no axioms) and `formal/vectors` is
   regenerated without diff; every `crates/*/tests/spec.rs` passes.
3. **Conformance**: `make test`: each crate's module E2E and the `archon-conformance` suites on every backend.
4. **Precision**: the conformance suites against `archon-reference` and HF fixtures, with the tolerance constants in
   `archon-conformance` (`backend::tol_for`, `backend::tol_sdpa_backward`, `model::FixtureTol`, `processor::LOG_MEL`, …),
   and `make parity parity-exact`.
5. **Performance** (soft): `make bench` on the fixed corpus (same machine), report committed under
   `bench/results/<milestone>/`; `make gate` prints the verdicts against `bench/results/m0/*.json` and warns on a miss,
   which the PR states with its cause; `make gate-strict` turns misses into failures.

## Rules

### Tests
- No unit tests: no `#[cfg(test)]`, `#[test]`, `mod tests` or test-only items under any `src/`; no Python test reaches
  an underscore name.
- Only module E2E tests: a module is a crate (Python: a `skydive` module, `tests/test_<module>.py`). Tests live in
  `tests/`, drive the public API from inputs to outputs, and cover the module's abstract I/O spec: input domain
  (normal, boundary, empty, invalid → the specified error) × output contract (exact where the spec determines it,
  invariants otherwise). Files are organized by spec clause; tests are named after the clause.
- Fakes only at process boundaries (HTTP, subprocess, filesystem, clock, OS APIs).
- Each contract of `archon-conformance` has a deliberately broken variant in `crates/archon-conformance/tests/flaws.rs`
  that must fail.
- Never loosen a tolerance to make a test pass without root-causing the error.

### Comments and documentation
- No comments in any source (Rust, Metal, C/C++, Python, AnTT, TOML, shell). Allowed: machine directives (`# noqa`,
  `# type:`), shebangs, `# /// script` blocks. CLI help is `#[command(about = …)]` / `#[arg(help = …)]`.
- No docstrings. No `.md` files other than `README.md` and `AGENTS.md`.

### Formal
- `formal/` is an AnTT project (`third_party/rattle`): one module per abstraction; each holds an abstract model of the
  interface, its spec functions and theorems. `<Module>Vectors.antt` builds the vectors; `Json.antt` renders them.

  | module | abstraction | vectors → `tests/spec.rs` |
  |---|---|---|
  | `Kv`, `KvStore` | `BlockAllocator`, `PagedStore` ⊑ `DenseStore`, begin → attend → commit/abort | `kv`, `kv_store` → archon-nn |
  | `Sampler` | Philox4x32-10, draws keyed by (seed, tokens generated) | `sampler` → archon-engine |
  | `PrefixCache` | media-aware block hash chain ⇔ shared prefix | `prefix_cache` → archon-engine |
  | `Engine` | any schedule (batching, chunking, cache, preemption) ≡ solo decode | — |
  | `Text` | stop-sequence truncation, chunking-invariant | `text` → archon-tokenizer |
  | `Rl` | GRPO advantages, staleness filter, submission modes | `rl` → archon-train, archon-rl |
  | `Softmax` | blocked online softmax ≡ full softmax | — |
- No holes, no `axiom`; assumptions (hash injectivity, row-independent steps, …) are explicit hypotheses.
- Spec functions generate `formal/vectors/<module>.json` through `tools/formal/gen_vectors.py`; the implementing
  crate's `tests/spec.rs` reproduces every vector bit-exactly.
- Changing specified behavior: change the spec, re-prove, regenerate vectors, then change the Rust.
- A new interface or contract gets a spec module or theorem, vectors where its I/O is discrete, and a flaw.

### Architecture
- **Adding a backend**: implement `archon_core::Backend` (primitives required, fused ops optional overrides) → a test in
  the backend crate calling `archon_conformance::{backend, kv}::check_all::<B>()`, `model::check_fixture::<B>`,
  `engine::check_fixture::<B>(dir, &Settings::new(exact))` (`exact` only if batch-invariant), `grad::check_ops::<B>()`,
  `train::check_fixture::<B>`, `rl::check_fixture::<B>` → one `BackendKind` variant + one `dispatch` arm in
  `crates/archon-cli/src/backends.rs`.
- **Adding a model family**: `archon-models/<family>/` with serde config, layers addressed by canonical HF names
  (+ a `WeightNaming` dialect per converter), host-side positions, `Model<B>`, and a request processor (`MediaProcessor`,
  `PromptExpander`, `ToolParser`, wired into a `ChatFormat`) → one `Family` impl (`NAME`, `MODEL_TYPES`, `load_model`,
  `processor`) → one entry in `families!` (`archon-models/src/lib.rs`) → tiny fixtures (`gen_fixtures.py`), processor
  fixtures (`gen_processor_fixtures.py`) → `model::check_fixture` and `processor::check_fixture` pass, plus flaws.
- Processor fixtures own the processor cases: each case is asserted once, in `archon-conformance`; crate tests cover
  intermediate stages. Real-checkpoint model fixtures reuse those chats (`real_cases.REQUESTS`), so changing a
  processor chat means regenerating `fixtures/hf/*`.
- Model code is written once, generic over `B: Backend`; no backend-specific code in `archon-models` / `archon-nn`.
- Models never own KV memory: attention layers call `AttentionStore::attend` with the step's packed rows; layouts are
  `KvStore`s (`begin` → `attend` per layer → `commit` / `abort`), checked against `DenseStore`.
- The engine is model- and backend-agnostic: `archon-engine` depends only on `archon-core` traits plus `PagedStore`.
  Output never depends on batch composition, chunking, caching or preemption (oracle: solo dense decode); samplers
  draw from `(seed, tokens generated)`, never from batch position.
- Metal kernels (`crates/archon-mlx/src/*.metal`) compile at run time through `mlx_fast_metal_kernel`; keep the default
  composition as fallback for uncovered shapes, an E2E test in `crates/archon-mlx/tests` against that composition, and
  the reduction partition a function of per-sequence data only.
- MLX precision: archon-mlx disables TF32 f32 GEMMs at init (`MLX_ENABLE_TF32=0`); only `--mode fast` may call
  `archon_mlx::set_tf32(true)`.
- mlx-c FFI: install the error handler before any call (`ffi::init`); MLX streams are per thread; `extern "C"`
  callbacks never panic (return non-zero on error).
- Never edit `third_party/`; patch MLX through `MLX_PATCHES` (upstream backports, dropped when the pin includes them),
  mlx-c through `MLX_C_PATCHES` or `crates/archon-mlx-sys/ext/` (all in `crates/archon-mlx-sys/build.rs`); a patch
  that does not match exactly once fails the build.
- Infra (`crates/`) is Rust. Python only in `tools/` and `agent/`; agents never import infra internals.
- Commits written with Copilot carry `Co-authored-by: Copilot <223556219+Copilot@users.noreply.github.com>`.
