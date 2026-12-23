# AGENTS.md — working in nano-areal v0.3 (archon)

nano-areal v0.3 is a Rust rewrite: **archon**, a single-process train+infer
runtime for Apple silicon (M4/M5, `aarch64-apple-darwin` only), multimodal
only (Qwen3-VL, Qwen-Omni). The v0.2 Python stack lives at tag `v0.2`.
Plan: `docs/v0.3-plan.md`. Contracts and tolerances: `docs/CONTRACTS.md`.

## Layout

```
crates/archon-core         Backend / Model / AttentionStore / KvStore / WeightSource / WeightNaming contracts, PagedMeta, QuantSpec, Tensor<B>
crates/archon-reference    CPU oracle backend (f64 accumulation) = executable spec
crates/archon-mlx-sys      builds vendored MLX + mlx-c (cmake) + bindgen; ext/ = our mlx-c extension
crates/archon-mlx          MLX backend over our own FFI (`Mlx: Backend`), device/memory/TF32, Metal kernels (*.metal)
crates/archon-nn           generic layers (Linear, RmsNorm, LayerNorm, Embedding — dense or quantized; Weights);
                           KV stores (DenseStore, PagedStore + BlockAllocator)
crates/archon-media        image decode, HF-exact resize (torchvision / Pillow bicubic), Qwen-VL patchify + video sampling
crates/archon-tokenizer    tokenizers + minijinja chat templates (Python semantics), PromptExpander, ChatFormat, ToolParser (hermes)
crates/archon-models       model families (qwen3_vl): `Family` adapter (model + Processor) + `families!` registry by HF model_type
crates/archon-engine       continuous-batching engine: scheduler (chunked prefill incl. media, preemption), prefix cache
                           (media-aware block hashes), encoder cache, Philox sampler; EngineHandle (engine thread + streams)
crates/archon-conformance  backend op suite, kv store suite, HF-fixture model suite, engine suite, HF processor suite, tests/flaws
crates/archon-server       axum OpenAI (/v1/chat/completions) + Anthropic (/v1/messages) serving over EngineHandle:
                           media policy, text pipeline (detok -> stop -> tool calls), fail-closed accounting, InteractionSink,
                           x-archon-episode / -adapter / -record headers, router_with (extra routes behind auth)
crates/archon-rl           RL runtime: trajectories, buffer, runner, EpisodeRecorder, AgentApi (/v1/rl/* for external agents)
crates/archon-bench        serving load generator, image corpus, memory sampler
crates/archon-cli          `archon` binary: probe | parity | bench | serve [--train] | rl
agent/                     agents, any language, using archon only through HTTP or its public in-process API:
                           battlegrounds/mini-skydive (Rust), battlegrounds/python (Python, uv/pytest/ruff), omni (Rust)
fixtures/                  HF golden fixtures (tiny random configs) + MANIFEST.json sha256
fixtures/hf/               real-checkpoint fixtures (gitignored; reference a local HF snapshot)
fixtures/processor/        HF processor fixtures (media PNGs, cases.json; tokenizer from the local HF snapshot)
tools/fixtures/            gen_fixtures.py (uv script, transformers/torch; tiny or --checkpoint),
                           gen_mlx_fixtures.py (mlx-vlm oracle, quantized checkpoints),
                           gen_processor_fixtures.py (HF processor oracle) — the only Python under crates/ tooling
third_party/{mlx,mlx-c}    git submodules (pinned)
```

## Commands

```sh
git submodule update --init --recursive        # first checkout
cargo build --workspace                         # first build compiles MLX (~minutes)
cargo test --workspace                          # all suites (GPU tests need Metal)
cargo clippy --workspace --all-targets          # must be warning-free
cargo fmt --all                                 # rustfmt.toml: max_width 120
cargo run --release -p archon-cli -- probe --gemm --bandwidth  # GEMM TFLOP/s + decode roofline GB/s
cargo run --release -p archon-cli -- parity --backend mlx      # ops + kv + model + engine + processor fixtures
cargo run --release -p archon-cli -- parity --backend reference --suite engine   # engine suite, bit-exact mode
cargo run --release -p archon-cli -- parity --suite processor -v   # processor checks only, per check
cargo run --release -p archon-cli -- bench table bench/results/m0/*.json   # baseline report
cargo run --release -p archon-cli -- serve --model mlx-community/Qwen3-VL-4B-Instruct-4bit --port 8000
cargo run --release -p archon-cli -- serve --model <model> --train --out runs/agent --train-temperature 0.7  # agent RL API
(cd agent/battlegrounds/python && uv venv -p 3.13 .venv && uv pip install --python .venv/bin/python -e '.[dev]' \
    && .venv/bin/python -m pytest -q && .venv/bin/ruff check .)   # Python agent
cargo run --release -p archon-cli -- bench serve --url http://127.0.0.1:8000 --model <id> --pid <server pid> \
    --extra '{"ignore_eos":true,"logit_bias":{"151645":-100,"151643":-100},"top_p":1.0,"top_k":0}'
uv run tools/fixtures/gen_fixtures.py --out fixtures            # regenerate fixtures
uv run tools/fixtures/gen_processor_fixtures.py --checkpoint <hf snapshot> --out fixtures/processor/qwen3-vl
# real-checkpoint fixtures (see docs/CONTRACTS.md §2; their request cases read
# fixtures/processor/qwen3-vl, so regenerate that first), then check one:
uv run tools/fixtures/gen_fixtures.py --checkpoint <hf snapshot> --layers 4 --out fixtures/hf/qwen3-vl-4b-l4
~/.cache/nano-areal-bench/venv-mlxvlm/bin/python tools/fixtures/gen_mlx_fixtures.py \
    --checkpoint <mlx-community snapshot> --layers 4 --out fixtures/hf/qwen3-vl-4b-4bit-l4
cargo run --release -p archon-cli -- parity --suite model --fixture fixtures/hf/qwen3-vl-4b-4bit-l4
```

- Cargo may print `failed to auto-clean cache data ... Permission denied`;
  that is environment noise, not a build error.
- If a freshly built binary is killed at launch (`Killed: 9`, AMFI
  "Unrecoverable CT signature issue"), re-sign it: `codesign -f -s - target/release/archon`.

## Rules

- **Contracts first.** Every operator documents requires/ensures in
  `archon-core/src/backend.rs`; tolerances live in `docs/CONTRACTS.md` and
  `archon-conformance`. Never loosen a tolerance to make a test pass without
  root-causing the error (e.g. the TF32 finding below).
- **Adding a backend**: implement `archon_core::Backend` (primitives required,
  fused ops optional overrides) → add a test calling
  `archon_conformance::backend::check_all::<B>()`,
  `archon_conformance::kv::check_all::<B>()` and
  `archon_conformance::model::check_fixture::<B>(fixture_dir(..))` and
  `archon_conformance::engine::check_fixture::<B>(fixture_dir(..), &Settings::new(exact))`
  (`exact` only if the backend is batch-invariant) → register
  one `BackendKind` variant + one `dispatch` arm in `crates/archon-cli/src/backends.rs`.
- **Adding a model family**: `archon-models/<family>/` with config (serde),
  layers addressed by canonical HF names (+ a `WeightNaming` dialect per
  converter, e.g. mlx-community), host-side positions, `Model<B>` impl, and a
  request processor (a `MediaProcessor` from archon-media, a `PromptExpander`
  for its placeholders, a `ToolParser`, wired into a `ChatFormat`) → one type
  implementing `archon_models::Family` (`NAME`, `MODEL_TYPES`, `load_model`,
  `processor`) → one entry in the `families!` registry in `archon-models/src/lib.rs`
  (generates `FAMILIES` and the `load` / `load_processor` dispatch) → fixtures:
  tiny model fixtures with `gen_fixtures.py`, processor fixtures with
  `gen_processor_fixtures.py` → `model::check_fixture` and
  `processor::check_fixture` must pass, plus flaws for anything new.
- **Processor fixtures own the processor cases**: each case is asserted once,
  in `archon-conformance`; crate tests cover only intermediate stages
  (resize kernels, decode, resized frames, frame indices). Real-checkpoint
  model fixtures reuse those chats as request cases (`real_cases.REQUESTS`)
  and the model suite checks the link (`<case>: request`), so changing a
  processor chat means regenerating the `fixtures/hf/*` fixtures too.
- **Model code is written once**, generic over `B: Backend`; no backend-specific
  code in `archon-models`/`archon-nn`.
- **Models never own KV memory**: attention layers call
  `AttentionStore::attend` with the step's packed rows; memory layouts are
  stores (`KvStore` for the engine, step protocol `begin` → `attend` per layer
  → `commit`/`abort`), checked against `DenseStore` by the kv suite.
- **The engine is model- and backend-agnostic**: `archon-engine` depends only
  on `archon-core` traits (`Model<B>`, `KvStore<B>`) plus `archon-nn`'s
  `PagedStore`; scheduling never inspects a family. Output must not depend on
  batch composition, chunking, caching or preemption (the engine suite's
  oracle is a solo dense decode), and samplers draw from `(seed, tokens
  generated)`, never from batch position.
- **Metal kernels** (`crates/archon-mlx/src/*.metal`): kernel bodies compiled at
  run time through `mlx_fast_metal_kernel` (no Metal toolchain); keep the
  default composition as fallback for uncovered shapes, a unit test against
  that composition, and the reduction partition a function of per-sequence
  data only (batch invariance; the kv suite checks it exactly).
- **Flaws**: each new contract gets a deliberately broken variant in
  `crates/archon-conformance/tests/flaws.rs` that must fail.
- **Performance claims** come from `archon bench serve` on the fixed corpus;
  reports go in `bench/results/<milestone>/` with methodology in `bench/README.md`.
  M1+ must meet the M0 targets there (same command, same machine).
- **MLX precision**: archon-mlx disables MLX's default TF32 f32 GEMMs at init
  (`MLX_ENABLE_TF32=0` via `archon_mlx_config_update`); only `--mode fast` may
  call `archon_mlx::set_tf32(true)`.
- **mlx-c FFI**: install our error handler before any call (`ffi::init`); MLX
  streams are per thread; callbacks (`extern "C"`) must never panic — return
  non-zero on error.
- **Patching MLX/mlx-c**: never edit `third_party/`; add a patch to
  `MLX_C_PATCHES` or a file under `crates/archon-mlx-sys/ext/`.
- Infra (`crates/`) is Rust; Python only in `tools/` and agents under
  `agent/` (which never import infra internals). Commits carry
  `Co-authored-by: Copilot <223556219+Copilot@users.noreply.github.com>`
  when written with Copilot.
