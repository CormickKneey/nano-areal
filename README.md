<div align="center">

# nano-areal v0.3 · archon

**面向 Apple Silicon（M4/M5）的 Rust 训推一体多模态强化学习运行时**

<p>
  <img src="https://img.shields.io/badge/platform-macOS%2026%20·%20M4%2FM5-black" alt="macOS M4/M5">
  <img src="https://img.shields.io/badge/lang-Rust%201.94-orange" alt="Rust">
  <img src="https://img.shields.io/badge/compute-MLX%200.33%20+%20own%20FFI-blue" alt="MLX">
  <img src="https://img.shields.io/badge/models-Qwen3--VL%20·%20Qwen--Omni-green" alt="Qwen3-VL / Qwen-Omni">
  <img src="https://img.shields.io/badge/status-M6-lightgrey" alt="M6">
</p>

</div>

> v0.2（Python：vllm-metal 推理 + PyTorch MPS 训练 + FastAPI 代理）见 tag [`v0.2`](https://github.com/CormickKneey/nano-areal/tree/v0.2)。

## 为什么重写

v0.2 在一台 Mac 上跑异步智能体 RL 需要三个进程、两份权重（4bit 推理 + bf16 训练），一次 GRPO 更新约 1000s、峰值 26GB，且每轮训练都要停掉推理服务。v0.3 用一个 Rust 进程 **archon** 同时完成推理、训练与 RL 编排：

- **单进程、单份量化基座**：推理与 QLoRA 训练共享同一份 4bit 权重，LoRA 作为热插拔 policy 版本，无需重启推理。
- **on-policy 精确性**（目标定理）：exact 模式下，采样时的 behavior logprob 与训练重算的 logprob 逐位相等。
- **多模态优先**：只支持 Qwen3-VL 与 Qwen-Omni（图像/视频/音频）；纯文本也走同一条多模态路径。
- **自有计算栈**：MLX core + 自维护 mlx-c FFI（跟进 MLX 0.33，启用 M5 Neural Accelerator）+ 自写 Metal 热点内核。

工程方法借鉴 [anthropics/rattle](https://github.com/anthropics/rattle)：CPU 参考后端作为可执行规范、HF golden fixtures 对拍、每个契约都有故意写坏的 `flaws` 变体、固定语料的 bench 报告。

## 目标示例

智能体放在 `agent/`（任意语言，只经 HTTP 或进程内接口使用 archon），基础设施放在 `crates/`。

| 示例 | 内容 |
|---|---|
| **[mini-skydive](agent/battlegrounds/mini-skydive)** | 炉石酒馆战棋在线 RL 智能体精简版：日志解析 + 关键帧 → 合法动作 → 点击执行，名次奖励，在线更新且不重启推理；附确定性模拟器与回放环境 |
| **[battlegrounds/python](agent/battlegrounds/python)** | v0.2 的 Python 战棋智能体（含实机识图、UI grounding）完整迁移：不再依赖训练框架，只作为 OpenAI 兼容客户端连 `archon serve --train`，每局结束把回合回报 POST 到 `/v1/rl/groups`，archon 在同一进程里录制、训练并热切换 adapter |
| **[omni-rl](agent/omni)** | Qwen-Omni 全模态 RL（Qwen2.5-Omni-3B thinker）：确定性合成的音频 / 音视频选择题（数哔声、比音高、哔声响时屏幕颜色——视频音轨按 TMRoPE 交错），答案从信号重新推出验证，单进程 GRPO；Qwen3-Omni-30B-A3B（MoE）为 stretch |

## 架构与扩展接口

```
archon-core         Backend（算子契约，含 affine 量化与 paged KV 算子）· Tensor<B> · Model<B> · AttentionStore<B> / KvStore<B> · Adapter<B> / Layered · WeightSource · WeightNaming
archon-nn           泛型层：Linear · RmsNorm · LayerNorm · Embedding（稠密/量化）· KV store：DenseStore / PagedStore（块分配）
archon-media        图像解码 · 与 HF 逐位一致的缩放（torchvision / Pillow bicubic）· Qwen-VL patchify · 视频抽帧 · 音频：WAV 解码 · 重采样 · Whisper log-mel
archon-tokenizer    tokenizers + minijinja chat 模板（Python 语义）· PromptExpander · ChatFormat · ToolParser（hermes）
archon-models       模型族（qwen3_vl · qwen2_5_omni thinker）：Family 适配接口（模型 + 请求处理器）+ 按 HF model_type 分发的 families! 注册表
archon-engine       连续批处理引擎：含媒体的分块 prefill · 抢占重算 · 媒体感知前缀缓存 · 编码缓存 · Philox 采样 · adapter 热切换（每 token 带 policy 版本）· EngineHandle（引擎线程 + 事件流 + job）
archon-train        Grad<B>（任意后端之上的反向模式自动微分后端）· LoRA（PEFT 导出）· GRPO/DrGRPO/CISPO/GSPO + KL · AdamW · 逐层 checkpoint 的可恢复 Trainer
archon-rl           训推同进程 RL：Trajectory（逐 token behavior logprob + policy 版本、媒体按内容哈希）· jsonl 轨迹存储与回放 · staleness 容量 + off-policy 过滤 · Environment / Tasks / Reward · 多轮 EpisodeBuilder / HTTP EpisodeRecorder · 推理优先的 run（训练 micro-batch 作为引擎空闲 job）· AgentApi（/v1/rl/* 外部智能体提交奖励 → 训练）
backends            archon-reference（CPU oracle）· archon-mlx（Metal，含自写 MSL paged decode 内核）· archon-metal（计划）
archon-conformance  后端算子 / KV store / HF 模型 fixture / 引擎 / HF 处理器 fixture / 自动微分 / 训练 / RL 八套一致性套件 + flaws
archon-server       OpenAI / Anthropic 兼容服务（SSE、tools、token ids、logprobs、fail-closed）+ InteractionSink（RL 录制钩子）· x-archon-episode / -adapter: base / -record 请求头 · router_with 挂载扩展路由
archon-bench        OpenAI 兼容流式压测（TTFT / decode / 吞吐 / 内存）
archon-cli          archon probe | parity | bench (serve | engine | train) | serve [--train] | rl
```

- **新增后端**：实现 `Backend` 的约 25 个原语（融合算子有默认组合实现，可覆盖为快核）→ 测试里调用 `backend::check_all::<B>()`、`kv::check_all::<B>()`、`model::check_fixture::<B>()` 与 `engine::check_fixture::<B>()` → 在 `archon-cli/src/backends.rs` 注册一行。
- **新增模型**：在 `archon-models/<family>/` 实现 config / 位置计算 / `Model<B>`（按 HF 规范权重名编写；其他转换器的命名与布局差异由一个 `WeightNaming` 方言适配，如 mlx-community）和请求处理器（archon-media 的 `MediaProcessor` + 占位符 `PromptExpander` + `ToolParser` 组成 `ChatFormat`）→ 实现一个 `Family`（`NAME` / `MODEL_TYPES` / `load_model` / `processor`）→ 在 `families!` 注册表加一行 → 用 `gen_fixtures.py`、`gen_processor_fixtures.py`（Omni：`gen_omni_fixtures.py`）生成 fixtures，跑同一套 conformance；真实检查点再用 `--checkpoint`（HF）/ `gen_mlx_fixtures.py`（量化）生成对拍。
- **训练是后端无关的**：`Grad<B>` 对任意 `B: Backend` 记录反向 tape，所以新后端实现 `Backend` 即可训练，再跑 `grad::check_ops::<B>()`（算子反向 vs 有限差分）、`grad::check_model::<B>()`（LoRA 全模型梯度）与 `train::check_fixture::<B>()`（训练端 logprob == 引擎 behavior logprob、热切换、PEFT 往返）；新模型只需通过 `Layered` 暴露 adapter sites。
- **新增 RL 任务 / 智能体**：单轮可验证任务实现 `Tasks`（或直接用 `archon rl` 的 parquet 输入）+ `Reward`；多轮智能体实现 `Environment::rollout`（进程内经 `EngineHandle` 采样，`EpisodeBuilder` 拼接多轮，或让任意 OpenAI 兼容智能体带 `x-archon-episode` 头走 HTTP 由 `EpisodeRecorder` 录制），然后交给 `archon_rl::run`；进程外任意语言的智能体直接用 `archon serve --train` + `/v1/rl/groups` 提交每个 episode 的奖励（[CONTRACTS §2j](docs/CONTRACTS.md)），无需实现任何 Rust 接口；跑 `rl::check_fixture::<B>()` 验证新后端上的版本 / 漂移 / 复现契约。
- **新增 KV 内存布局**：实现 `KvStore<B>`（`begin` → 每层 `attend` → `commit` / `abort`），按 kv 套件的随机调度与 `DenseStore` 对拍；模型只看到 `AttentionStore`，无需改动。
- **引擎与模型 / 后端解耦**：archon-engine 只依赖 `Model<B>` / `KvStore<B>` trait，新增模型或后端无需改引擎；引擎套件以单请求 dense decode 为 oracle，验证批组成、分块、缓存、抢占都不改变输出。
- 模型代码只写一次，对所有后端单态化。契约与容差见 [docs/CONTRACTS.md](docs/CONTRACTS.md)。

## 快速开始

需要 macOS 26.2+ SDK（Xcode 26.2+）、Metal Toolchain、Rust 1.94+、cmake。

```sh
git clone --recurse-submodules https://github.com/CormickKneey/nano-areal && cd nano-areal
xcodebuild -downloadComponent MetalToolchain    # 若尚未安装
cargo build --release -p archon-cli             # 首次会编译 MLX

./target/release/archon probe --gemm --bandwidth  # GPU / NAX / 内存预算 / GEMM 吞吐 / decode 带宽 roofline
./target/release/archon parity --backend mlx    # 算子 + KV store + HF 模型 + 自动微分 + 训练 + RL + 引擎 + 处理器 fixtures
cargo test --workspace

# OpenAI / Anthropic 兼容服务（模型目录或 HF 缓存中的 repo id）
./target/release/archon serve --model mlx-community/Qwen3-VL-4B-Instruct-4bit --port 8000

# 在同一份 4bit 基座上做一次 QLoRA RL update（S4 形状组；--image 1280x720 带图，--profile 分规则计时）
./target/release/archon bench train --model mlx-community/Qwen3-VL-4B-Instruct-4bit --steps 2

# 单进程 GRPO：引擎采样 + QLoRA 训练 + adapter 热切换（CLEVR-count parquet，可验证奖励）
./target/release/archon rl --model mlx-community/Qwen3-VL-4B-Instruct-4bit \
  --train clevr_count_70k/train-00000-of-00021.parquet --test clevr_count_70k/test-00000-of-00001.parquet \
  --steps 30 --eval-every 5 --out runs/clevr

# 任意语言智能体的在线 RL：服务 + 录制 + 按 POST 的奖励训练 + adapter 热切换（Ctrl-C 保存，--resume 续训）
./target/release/archon serve --model mlx-community/Qwen3-VL-4B-Instruct-4bit --port 8000 \
  --train --out runs/agent --train-temperature 0.7
# 智能体照常调 /v1/chat/completions，结束后 POST /v1/rl/groups {"episodes": [{"id": "<response id 或 x-archon-episode>", "reward": 1.0}]}
# Python 战棋智能体见 agent/battlegrounds/python

# mini-skydive：模拟器上的在线 RL（实机 / 回放见 agent/battlegrounds/mini-skydive）
cargo run -p mini-skydive -- train --steps 20 --eval-every 5 --out runs/skydive

# omni-rl：Qwen2.5-Omni-3B 音频 / 音视频选择题 GRPO（任务导出 / 评测见 agent/omni）
cargo run -p omni-rl -- train --out runs/omni
```

`archon serve` 提供 `/v1/chat/completions`、`/v1/messages`（含 SSE 流式、tools、`return_token_ids` / logprobs）、`/tokenize`、`/metrics`。图像用 data URL；本地文件需 `--allowed-local-media-path <dir>`，远程 URL 需 `--allow-remote-media`；视频以帧列表传入 `{"type": "video", "video": [urls], "fps": 2}`（Qwen2.5-Omni 可加 `"audio": <WAV url>` 作为音轨）；音频（Omni）用 `input_audio`（base64 WAV）或 `audio_url`。不支持的参数（惩罚项、结构化输出、强制 tool choice、音频输出）直接 400，不静默忽略。契约见 [docs/CONTRACTS.md §2e](docs/CONTRACTS.md)。

M5 Pro 上的 `archon probe --gemm --bandwidth`：

```
device     Apple M5 Pro (applegpu_g17s, gpu gen 17, metal yes)
NAX        yes
memory     24.0 GiB unified, GPU working set 17.8 GiB, max buffer 13.3 GiB
mlx        0.33.0 (tf32 off)
gemm 4096³  bf16 24.5 TFLOP/s | f32 5.9 | f32+tf32 19.6
bandwidth  stream read 257 GB/s | qmv 4-bit 228 GB/s | matvec bf16 244 GB/s
roofline   decode c=1 <= 228 tok/s per GB of 4-bit weights read per token
```

Qwen3-VL-4B-4bit 每 token 约读 2.26 GB 权重，c=1 decode 上限约 101 tok/s（共享机器上 ±8%）。

M0 服务基线（Qwen3-VL-4B-Instruct-4bit，每请求一张 1280x720 图，固定解码 256 token，详见 [bench/README.md](bench/README.md)）：

| engine | c | TTFT p50 (s) | decode tok/s/req | output tok/s | peak mem (GiB) |
|---|---:|---:|---:|---:|---:|
| mlx-vlm 0.8.6 | 1 | 0.554 | 91.4 | 76.6 | 5.51 |
| mlx-vlm 0.8.6 | 8 | 4.125 | 45.6 | 211.3 | 7.41 |
| vllm-metal 0.35.0 | 1 | 0.516 | 83.6 | 71.7 | 6.24 |
| vllm-metal 0.35.0 | 8 | 3.408 | 47.7 | 234.7 | 6.86 |

archon M1 引擎的目标是逐档不差于两者较优值。

## 进度

| 里程碑 | 内容 | 状态 |
|---|---|---|
| **M0 探针** | workspace、mlx-c FFI（macOS 26.2 SDK / NAX）、autograd·custom VJP·compile 探针、tiny Qwen3-VL 在 reference + MLX 对齐 HF、基线测量 | 完成 |
| M1 多模态引擎 | ViT + M-RoPE + DeepStack + 4bit 语言塔、paged KV、含媒体的连续批处理、前缀缓存、OpenAI/Anthropic SSE | 完成：M1.1 量化与真实权重完成；M1.2 完成——处理器（图像/视频/模板/token ids）对 HF 逐位一致，真实媒体请求端到端 logits/greedy 对 HF(bf16) 与 mlx-vlm(4bit) 一致；M1.3 完成——`AttentionStore`/`KvStore` 契约、PagedStore 与 dense 一致（reference 逐位、MLX 容差内、batch-invariant 逐位），MSL paged decode 内核比 gather + sdpa 快 3.2–4.4×；M1.4 完成——连续批处理引擎（含媒体分块 prefill、前缀/编码缓存、抢占、Philox 采样），批组成不改输出；M1.5 完成——`archon serve`（OpenAI + Anthropic），代理契约测试全过，真实 4bit 模型服务 skydive 式 prompt（2.5k token + 1280x720 帧 + tools）；M1.6 完成——融合 Metal kernel、split-KV、权重拼接、async eval，c=1 三项与 c=4/8 的 TTFT/吞吐达到 M0 目标，c≥4 单请求 decode 转 M6（见 `bench/README.md`） |
| M2 训推一体 | QLoRA 共享基座、backward、4 种 loss、AdamW、adapter 热切换、exact 模式 | 完成：`Grad<B>` 自动微分后端（任意后端即可训练）、LoRA adapter 契约与引擎热切换（每 token 带 policy 版本）、可恢复 Trainer；reference 上训练端 logprob 与引擎 behavior logprob 逐位一致（MLX 6e-6）；S4 组一次 update 77.6 s（v0.2 1072 s，13.8×），峰值 7.2 GiB（v0.2 26.2 GB） |
| M3 RL 运行时 | 轨迹存储、推理优先时分调度、off-policy、partial rollout | 完成：`archon-rl`（`Environment` / `Tasks` / `Reward` / `Evaluator` 接口，AReaL 式 staleness η + off-policy 过滤，生成与训练在同一引擎线程上交错，轨迹含媒体可回放，多轮 episode 录制）；`archon rl` 在真实 4bit Qwen3-VL-4B 上 CLEVR-count GRPO 30 步：held-out 正确率 0.60 → 0.78（v10 峰值）/ 0.74（v30），格式率 0.70 → 0.99，生成完全被训练掩盖（wait 0） |
| M4 mini-skydive | Rust 智能体、回放环境、执行器、在线 RL 无重启 | 完成：`agent/battlegrounds/mini-skydive`（v0.2 游戏逻辑逐模块移植 + `Game` / `GameFactory` 接口：确定性模拟器、Power.log 回放、实机 tail + 截屏 + CGEvent；进程内智能体 `SkydiveEnv` / `SkydiveEval`）；真实 4bit Qwen3-VL-4B 在模拟器上 20 次在线 update（每次 4 局，adapter 热切换不重启）：评测平均名次 4.94 → 3.94、前四率 0.38 → 0.69，非法输出 5% → 0；决策延迟单局 p50 0.38 s / p95 1.36 s；实机决策与回放逐条一致 |
| M5 omni | 音频前端/编码器、TMRoPE、omni-rl | 完成：Qwen2.5-Omni 作为第二个模型族（一个目录 + 注册表一行，`Model<B>` / 引擎 / 训练 / RL 接口一行未改）；音频前端（WAV、重采样、Whisper log-mel，对 HF 1e-4 内）、音频编码器、TMRoPE 音视频交错（对 HF 逐位）；服务支持 `input_audio` / 视频音轨；真实 Qwen2.5-Omni-3B 全模态 parity（greedy 24/24）；`agent/omni` 在合成 AV-QA 上 GRPO：384 题 held-out 0.333 → 0.380（96 题 0.302 → 0.396，逐版不降），提升主要来自格式，pitch / sync 感知 30 步内未学到；发现并修复 GRPO 向选项字母 `A` 塌缩（`Tasks::group` 组内选项轮换） |
| M6 性能 | metal-native 变体、Metal 4 TensorOps、batch-invariant 内核 | 完成：注意力反向成为标准 `Backend::sdpa_backward` 算子（默认分块组合，任何后端可用；MLX 走融合 VJP，单次反向 2.1× 快），S4 update 82.3 → 75.6 s（backward −12%）；decode 一步一次回读，c=4 单请求 decode 达到 M0 目标（63.3），c=8 为 45.1（目标 47.7，仍差 5%）；metal-native / Metal 4 TensorOps（MLX 已走 Neural Accelerator）、exact 模式、投机解码未做，理由见 `docs/v0.3-plan.md` §16 与 `bench/README.md` |
| 智能体 / 基础设施拆分 | 合并 main #24、`agent/` 与 `crates/` 分离、任意语言智能体的在线 RL 接口 | 完成：请求级基座权重（`x-archon-adapter: base`，同批只对该请求屏蔽 LoRA，替代 v0.2 的 `X-Use-Base-Model`）与 `x-archon-record: 0`；`archon serve --train` + `/v1/rl/{groups,discard,status}`（服务端录制 → 智能体按 response id 提交奖励 → buffer / staleness 照旧 → 引擎空闲时训练、热切换；Ctrl-C 存 adapter，`--resume` 续训）；v0.2 Python 战棋智能体（含 #24）完整迁到 `agent/battlegrounds/python`，不再依赖 torch / MLX，67 个测试 + 对真实 archon 的端到端（2 局 → 2 次 update）；Rust mini-skydive 同步 #24 的宽高比锚点投影 |

完整计划见 [docs/v0.3-plan.md](docs/v0.3-plan.md)。

## License

MIT
