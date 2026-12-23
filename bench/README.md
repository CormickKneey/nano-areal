# bench — 固定语料性能报告

所有数字由 `archon bench serve` 产生，原始 JSON 在 `results/<milestone>/`，表格可用
`archon bench table bench/results/m0/*.json` 重新渲染。临时输出放 `bench/out/`（已 gitignore）。

## M0 基线（2026-12-22）

M1 多模态引擎的验收目标数字来自这里（plan §8：TTFT / 吞吐 ≥ M0 基线）。

### 环境

```
Device     Apple M5 Pro (applegpu_g17s, gpu gen 17, metal yes)
NAX        yes
memory     24.0 GiB unified, GPU working set 17.8 GiB, max buffer 13.3 GiB
mlx        0.33.0 (tf32 off)
gemm 4096³  bf16 24.5 TFLOP/s | f32 5.9 | f32+tf32 19.6      # archon probe --gemm
macOS 26.7.1
```

模型：`mlx-community/Qwen3-VL-4B-Instruct-4bit`（两个引擎读同一份 HF 缓存权重）。

### 方法

- **语料**：每个请求一张不同的确定性合成 PNG（1280x720，相当于一帧 mini-skydive 画面），
  seed 24301，语料 sha256 `1f04db977efd10d9807f9f3bf4435cf5cd1a14907bc7dcff014811ae81b53e2d`。
  图片互不相同，因此引擎的视觉/多模态缓存都不会命中。
- **请求**：OpenAI `/v1/chat/completions` 流式，`"Describe this image in detail."`，
  prompt 896 token（其中图像 880），temperature 0（harness 默认），**固定解码 256 token**：
  `--extra '{"ignore_eos":true,"logit_bias":{"151645":-100,"151643":-100},"top_p":1.0,"top_k":0}'`。
  mlx-vlm 不认 `ignore_eos`，靠 `logit_bias` 压掉 `<|im_end|>`/`<|endoftext|>`；两边实测 out tok 均值都是 256。
- **负载**：闭环，并发 c ∈ {1,4,8}，每档 max(4, 2c) 个请求，开测前 1 个 warmup。
- **指标**：TTFT = 首个内容 chunk 到达；单请求 decode tok/s = (out−1)/(last−TTFT)；
  output tok/s = 该档全部输出 token / 该档墙钟；分位数为 nearest-rank
  （c=1 只有 4 个样本，p95 即最大值）。
- **内存**：服务端进程树的 `phys_footprint`（含 Metal buffer；vllm-metal 含 API server + EngineCore），
  50 ms 采样取峰值。

### 引擎配置

| engine | 启动参数 |
|---|---|
| mlx-vlm 0.8.6（mlx 0.33.0） | `python -m mlx_vlm.server --model … --max-num-seqs 8`（连续批处理常开；采样参数相同的请求才会合批，本测全部相同） |
| vllm-metal 0.35.0（vllm 0.35.0+cpu，mlx 0.32.5） | `vllm serve … --max-model-len 8192 --max-num-seqs 8 --kv-cache-memory-bytes 2147483648 --no-enable-prefix-caching --generation-config vllm` |

两者均 `HF_HUB_OFFLINE=1`，一次只跑一个引擎。

### 结果

| engine | c | n | TTFT p50 (s) | TTFT p95 (s) | decode tok/s/req p50 | output tok/s | prompt tok | out tok | peak mem (GiB) | errors |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| mlx-vlm 0.8.6 | 1 | 4 | 0.554 | 0.554 | 91.4 | 76.6 | 896 | 256 | 5.51 | 0 |
| mlx-vlm 0.8.6 | 4 | 8 | 1.783 | 2.291 | 55.3 | 162.0 | 896 | 256 | 6.51 | 0 |
| mlx-vlm 0.8.6 | 8 | 16 | 4.125 | 4.727 | 45.6 | 211.3 | 896 | 256 | 7.41 | 0 |
| vllm-metal 0.35.0 | 1 | 4 | 0.516 | 0.522 | 83.6 | 71.7 | 896 | 256 | 6.24 | 0 |
| vllm-metal 0.35.0 | 4 | 8 | 1.961 | 2.218 | 63.0 | 167.2 | 896 | 256 | 6.56 | 0 |
| vllm-metal 0.35.0 | 8 | 16 | 3.408 | 3.912 | 47.7 | 234.7 | 896 | 256 | 6.86 | 0 |

warmup 后空闲 footprint：mlx-vlm 3.55 GiB，vllm-metal 5.66 GiB（含 2 GiB 预分配 KV 池）。

### M1 目标（逐档取两者较优值）

| c | TTFT p50 ≤ (s) | decode tok/s/req p50 ≥ | output tok/s ≥ | 参考：peak mem (GiB) |
|---:|---:|---:|---:|---:|
| 1 | 0.516 | 91.4 | 76.6 | 5.51 |
| 4 | 1.783 | 63.0 | 167.2 | 6.51 |
| 8 | 3.408 | 47.7 | 234.7 | 6.86 |

内存列只作参考，不是硬门槛。M1 验收用同一命令、同一语料、同一台机器复测。

### 注意事项

- **共享机器**：测量时有其他用户的应用常驻，开测前系统空闲内存约 53–56%，c=8 时降到 26–31%。
  vllm-metal 用 4 GiB KV 池在内存压力下起不来，所以统一用 2 GiB（8×(896+256) token 绰绰有余）。
- **未测 mistral.rs v0.9.5 / PMetal v0.9.0**：本机的企业终端安全策略
  （EndpointAspect，`ES_AUTH_RESULT_DENY`）会杀掉新编译的第三方原生二进制，两者都无法构建/启动；
  我们没有绕过该策略。PMetal 本身也不适用：它的 server 图像模型列表里没有 Qwen3-VL，且会把图像 prompt 串行化。
- 样本量较小（每档 4–16 个请求），p95 只作趋势参考。

### 复现

```sh
# 引擎安装与启动脚本在仓库外：~/.cache/nano-areal-bench/{SETUP.md,run-mlxvlm.sh,run-vllm-metal.sh}
cargo build --release -p archon-cli && codesign -f -s - target/release/archon
EXTRA='{"ignore_eos":true,"logit_bias":{"151645":-100,"151643":-100},"top_p":1.0,"top_k":0}'
./target/release/archon bench serve --url http://127.0.0.1:8101 \
  --model mlx-community/Qwen3-VL-4B-Instruct-4bit --label "mlx-vlm 0.8.6" \
  --extra "$EXTRA" --pid "$(pgrep -f 'mlx_vlm.server' | head -1)" --out bench/results/m0/mlx-vlm.json
./target/release/archon bench serve --url http://127.0.0.1:8102 \
  --model mlx-community/Qwen3-VL-4B-Instruct-4bit --label "vllm-metal 0.35.0" \
  --extra "$EXTRA" --pid "$(pgrep -f 'vllm serve' | head -1)" --out bench/results/m0/vllm-metal.json
./target/release/archon bench table bench/results/m0/*.json
```

## M1.3 微基准：paged decode attention（2026-12-23）

单层 decode attention，Qwen3-VL-4B 头布局（Hq 32 / Hkv 8 / D 128，bf16，块大小 16），每序列
q_len 1；36 次调用一起 eval、取 5 轮平均（GPU 先预热）。复现：
`cargo test -p archon-mlx --release --lib -- --ignored --nocapture bench_paged_decode`。

| c | ctx | Metal 内核 (µs) | 有效带宽 (GB/s) | gather + fast_sdpa (µs) | 加速 |
|---:|---:|---:|---:|---:|---:|
| 1 | 1024 | 19.5 | 215 | 65.7 | 3.4× |
| 1 | 4096 | 51.7 | 324 | 180.8 | 3.5× |
| 8 | 1024 | 102.3 | 328 | 444.0 | 4.3× |
| 8 | 4096 | 479.4 | 280 | 1556.6 | 3.2× |
| 32 | 1024 | 474.1 | 283 | 2073.3 | 4.4× |

有效带宽 = 读取的 K/V 字节 / 内核时间。对照 `archon probe --bandwidth` 的 stream read 257 GB/s：
36 次调用读同一份池，小工作集（c=1，8–34 MB）部分命中 SLC，数字偏高；大工作集
（c=8 ctx=4096，134 MB）280 GB/s，已到带宽上限。c=1 短上下文只有 8 个 threadgroup，并行度不足，
split-KV 留给 M1.6。


## M1 验收：archon（M1.6，2026-12-23）

同一台机器（M5 Pro 24 GB，共享）、同一语料与命令（上文协议），`archon serve --max-num-seqs 8`
（默认 `--kv-cache-gib 2 --max-batched-tokens 2048 --max-encoder-tokens 2048 --mlx-cache-gib 1`）。
原始结果：`bench/results/m1/archon.json`。

| c | TTFT p50 (s) | 目标 ≤ | decode tok/s/req p50 | 目标 ≥ | output tok/s | 目标 ≥ | peak mem (GiB) |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | **0.497** ✅ | 0.516 | **93.8** ✅ | 91.4 | **79.7** ✅ | 76.6 | 6.90 |
| 4 | **1.419** ✅ | 1.783 | 61.5 ❌ | 63.0 | **183.7** ✅ | 167.2 | 7.38 |
| 8 | **2.362** ✅ | 3.408 | 42.6 ❌ | 47.7 | **245.4** ✅ | 234.7 | 7.91 |

c=1 三项全部达标；c=4/8 的 TTFT 与吞吐达标（TTFT 比两家都低 20–31%），单请求 decode 未达标。
端到端时延（TTFT + 255 / decode）每档都优于两家：c=4 5.57 s（vllm-metal 6.01、mlx-vlm 6.39），
c=8 8.35 s（8.76、9.72）。

**为什么 c≥4 的单请求 decode 与 TTFT 是此消彼长**：闭环里每个请求的生命周期要与另外约 c−1 个
请求的 prefill（每个 ≈ 0.45 s，ViT 0.16 s + 文本 0.29 s，已在 MLX 25 TFLOP/s 的 roofline 上）重叠，
这段时间要么算进自己的 TTFT（先把整波 prefill 做完再 decode，vllm-metal 的点），要么算进别人的
decode 窗口（prefill 分块与 decode 同步混跑，archon 默认）。把预算调到整波一次 prefill
（`--max-batched-tokens 8192 --max-encoder-tokens 8192`，`bench/results/m1/archon-b8192.json`）
就换到另一侧：c=8 decode 55.5–55.8 ✅、TTFT 3.7–4.4 s ❌（c=4 decode 68.7–69.0 ✅、TTFT 1.87–2.10 s ❌；
共享机器上两次复测波动较大）。预算调小（512/1024）只会更差（c=8 decode 36–37）。

要两项同时达标只能缩短纯 decode 步：c=8 默认策略需要 ≤ 14.9 ms/步，而 roofline（4bit 权重
9.4 ms + lm_head ≈ 1 ms + KV 读取 ≈ 4 ms）≈ 14.4 ms，实测 17.85 ms。剩余开销（每层约 14 个小
kernel 的调度、KV 写入两次 scatter、采样前的 logits 回读与 CPU 采样期间 GPU 空闲）转入 M6：
流水化 decode（GPU 侧取样结果直接喂下一步）、KV 写入与 q/k norm+rope 合并、可选 int8 KV。

进程内引擎（`archon bench engine`，同语料，所有请求同时提交；纯 decode 步均值）：

| c | TTFT p50 (s) | decode tok/s/req | output tok/s | decode 步 (ms) |
|---:|---:|---:|---:|---:|
| 1 | 0.454 | 94.0 | 80.9 | 10.63 |
| 4 | 1.850 | 69.2 | 185.0 | 14.46 |
| 8 | 2.765 | 46.7 | 248.7 | 17.85 |

M1.6 的优化：阶段计时与 `archon bench engine`；
融合 Metal kernel（激活、GLU、rope 含 f32 表、`add_rms_norm`、`rms_norm_rope`，32 位索引）；
带偏置 linear 走 `addmm`；qkv 与 gate_up 权重拼接（`FusedLinear`）；残差加法并入下一个 norm；
split-KV paged decode（每分区 256 key）；rayon 并行 CPU 采样；每 6 层 `async_eval` 让 GPU 与建图重叠；
`--mlx-cache-gib` 限制 MLX buffer 缓存。正确性：真实 fixture 179/179（max|err| 4.2e-3 / 6.3e-4 /
5.0e-3），ops 套件 517 项。

```sh
HF_HUB_OFFLINE=1 ./target/release/archon serve --model mlx-community/Qwen3-VL-4B-Instruct-4bit \
  --port 8011 --max-num-seqs 8 &
./target/release/archon bench serve --url http://127.0.0.1:8011 \
  --model mlx-community/Qwen3-VL-4B-Instruct-4bit --label "archon M1.6" --concurrency 1,4,8 \
  --extra "$EXTRA" --pid $! --out bench/results/m1/archon.json
HF_HUB_OFFLINE=1 ./target/release/archon bench engine --model mlx-community/Qwen3-VL-4B-Instruct-4bit \
  --concurrency 1,4,8 --max-tokens 256 --temperature 0
```

## M2 验收：一次训练 update（2026-12-23）

`archon bench train`：在 `Grad<Mlx>` 上对同一份 4bit 基座做 QLoRA（rank 16，q/k/v/o/gate/up/down，
33.0M 参数，f32 因子 + AdamW），GRPO 损失 + KL 0.01（参考 = 不挂 adapter 的同一基座前向），
`micro_batch_tokens` 4096，逐层 checkpoint（反向逐层在新 tape 下重算）。合成 S4 形状组：18 条序列、
1177–1898 token（共 27,667，其中 13,828 计分）、两两一组的奖励对；`--image 1280x720` 时每条序列
另带一张不同的 1280x720 图（880 个视觉 token，冻结 ViT 编码；真实 GRPO 组内共享 prompt 图，编码会被缓存）。
原始结果：`bench/results/m2/train-s4-{text,image}.json`。

| 组 | update (s) | encode | forward | head + KL 参考 | backward | AdamW | 峰值 (GiB) |
|---|---:|---:|---:|---:|---:|---:|---:|
| S4 文本（step 1 / 2） | **77.6** / 80.6 | 0 | 11.9 | 13.4 | 52.3 | 0.1 | **7.2** |
| S4 + 1280x720 图（step 1 / 2） | **94.6** / 97.1 | 6.5 | 13.0 | 16.6 | 58.4 | 0.1 | 7.1 |

对照 v0.2 S4（`git show v0.2:docs/s4-training.md`，同一组形状，PyTorch MPS bf16 + 单独的 4bit 推理进程）：
policy + 冻结参考 preflight **548.8 s** + backward/optimizer **523.3 s**，driver 峰值 **26.2 GB**。

| 口径 | v0.2 | archon M2 | 倍数 |
|---|---:|---:|---:|
| 一次完整 update（preflight + 前向/反向/优化器） | 1072 s | 77.6 s | **13.8×** |
| 只比 backward/optimizer 阶段（archon：forward + backward + AdamW） | 523 s | 64.2 s | 8.1× |
| policy + 参考 logprob（archon：head + KL 参考前向） | 549 s | 13.4 s | 41× |
| 峰值内存 | 26.2 GB | 7.2 GiB | 3.6× 更少（目标 ≤ 12 GB ✅） |

plan 的 M2 线（“一次 update ≥ 10×”）按完整 update 达成；只比 v0.2 的 optimizer 阶段是 8.1×，
差距在注意力反向（见下），转入 M6。

**反向剖析**（`--profile`，6 条序列 9,223 token，backward 17.6 s；按规则的源码行计时，惰性的
重算前向记在第一个触发它的规则上）：注意力 5.1 s、量化 matmul 的转置（dx = g·Wᵀ）4.1 s、
LoRA linear 4.3 s（其中约 3.6 s 是逐层重算前向）、GLU 1.5 s、两种 norm 1.8 s、其余 < 1 s。
单次注意力反向（32/8 头、1537 token、因果）22.3 ms，而 MLX 融合前向只要 1.77 ms：分块重算的
5 个 f32 matmul 占 12.8 ms（M5 上 f32 GEMM 5.9 TFLOP/s，见 CONTRACTS §3；bf16 只要 5.5 ms），
其余约 9.5 ms 是分数块上逐元素的访存。M6 的融合 FlashAttention-2 反向内核（`Backend` 新算子，
默认实现即现在的分块组合）预计把这部分降到约 5 ms/次，S4 再省 ~12 s。

M2 期间的优化：注意力反向按 256 行分块、因果块只乘可见的 key（右下对齐）、FA2 的
`rowsum(dO∘O)` 代替 `rowsum(P∘dP)`、scale 放在 q 上（98 s → 78 s）；`quantized_matmul_rev`
在 ≥ 512 行时改为“反量化 + bf16 matmul”（4096×9728×2560：11.6 → 9.2 ms）；媒体编码在 encode
阶段求值（之前惰性地算进了第一次前向）。

```sh
HF_HUB_OFFLINE=1 ./target/release/archon bench train --model mlx-community/Qwen3-VL-4B-Instruct-4bit \
  --steps 2 --out bench/results/m2/train-s4-text.json
HF_HUB_OFFLINE=1 ./target/release/archon bench train --model mlx-community/Qwen3-VL-4B-Instruct-4bit \
  --steps 2 --image 1280x720 --out bench/results/m2/train-s4-image.json
# 分规则剖析：--sequences 6 --steps 1 --profile
```

## M3 验收：CLEVR-count GRPO（2026-12-23）

`archon rl`：真实 `mlx-community/Qwen3-VL-4B-Instruct-4bit`，训练集
`BUAADreamer/clevr_count_70k` 的 `train-00000-of-00021.parquet`（前 1024 行），held-out =
`test-00000-of-00001.parquet` 前 100 行（greedy，256 token）。GRPO（无 KL）、LoRA rank 16、lr 4e-5、
每步 8 组 × 8 条、温度 1.0、`max_tokens` 256、截断给 0 奖励、η = 1（每步训练与下一步的生成交错，
都在同一个引擎线程上）。奖励 = `<answer>` 里的整数等于标准答案（格式 = 有 `<think>` 与 `<answer>`）。
原始结果：`bench/results/m3/clevr/{run,config}.json`、`metrics.jsonl`（逐步）、`evals.jsonl`（含样例）。

| policy 版本 | 0 | 5 | 10 | 15 | 20 | 25 | 30 |
|---|---:|---:|---:|---:|---:|---:|---:|
| held-out 正确率 | 0.60 | 0.73 | **0.78** | 0.77 | 0.75 | 0.72 | 0.74 |
| held-out 格式率 | 0.70 | 0.86 | 0.92 | 0.97 | 0.98 | 1.00 | 0.99 |

| 训练步 | 1–5 | 6–10 | 11–15 | 16–20 | 21–25 | 26–30 |
|---|---:|---:|---:|---:|---:|---:|
| 训练奖励 | 0.71 | 0.75 | 0.90 | 0.92 | 0.94 | 0.93 |
| 平均长度 (token) | 196 | 183 | 136 | 113 | 105 | 86 |
| 截断（/64） | 17.8 | 15.2 | 5.2 | 1.8 | 1.4 | 1.4 |
| 每步 (s) | 59.9 | 65.8 | 48.7 | 29.8 | 38.4 | 27.9 |

- 基线的主要失败是推理过长被 256 token 截断；GRPO 先学会在预算内给出答案（格式率 0.70 → 0.99，
  长度 196 → 86），held-out 正确率 +18 点后在 0.72–0.78 之间（100 题的标准误约 0.04）。训练奖励继续
  升到 0.93，与 held-out 的差距是 train 分片较简单 + 只训 240 个 prompt。
- v0.2 在 CLEVR 上只有一个单样本监督 loss 探针（`git show v0.2:docs/s3-multimodal.md`，“not held-out
  accuracy or GRPO”），没有 GRPO 曲线可复现；这是本仓库第一条 VLM GRPO 曲线。
- 30 步 1684 s（含 7 次评测约 330 s），共生成 195k token；训练从不等数据（wait ≤ 7e-5 s），
  同时在途的版本差 ≤ 1，没有组被丢弃。每次 update 平均 21.1k token（8.7k 计分）、5.8 个 micro-batch：
  encode 0.3 s、forward 8.2 s、head 0.8 s、backward 29.0 s、AdamW 0.05 s——backward 仍是热点（M6）。
  有 2 步整组奖励相同（全对/全错），优势全 0，训练器跳过反向。
- behavior 与训练端 logprob：逐步 MAE 0.010–0.019、ratio 均值 1 ± 1.2e-3，30 步内不增长（不是同步
  问题，是 MLX 按形状选核的非 batch-invariant；逐位一致是 M6 exact 模式）。

```sh
D=~/.cache/archon/datasets/clevr_count_70k
HF_HUB_OFFLINE=1 ./target/release/archon rl --model mlx-community/Qwen3-VL-4B-Instruct-4bit \
  --train $D/train-00000-of-00021.parquet --test $D/test-00000-of-00001.parquet --test-limit 100 \
  --steps 30 --groups-per-step 8 --group-size 8 --lr 4e-5 --eval-every 5 --save-every 10 \
  --out bench/results/m3/clevr
```

## M4 验收：mini-skydive 在线 RL（2026-12-23）

`mini-skydive train`：真实 `mlx-community/Qwen3-VL-4B-Instruct-4bit`，确定性模拟器（8 人、3 回合，7 个
seed 决定的 bot），prompt = v0.2 系统提示 + 448x256 合成关键帧（112 个视觉 token）+ 状态/合法动作菜单（平均约 500 token，
上限 `--max-prompt-tokens 1536`）。
每步 1 组 = 同一 seed 的 4 局（并发），每个决策一条轨迹，奖励 = 折扣步回报（名次 +1…−1、γ = 0.95、
战斗血量差、剩金、非法 −0.15），按回合桶（`bg:early|mid|late`）组内归一；GRPO（无 KL）、LoRA rank 16、
lr 2e-5、温度 1.0、`max_tokens` 96、η = 1。评测 = 固定 seed 1000000.. 的 16 局 greedy。
原始结果：`bench/results/m4/skydive-grpo/{run,config}.json`、`metrics.jsonl`、`evals.jsonl`；
脚本基线与模型对局：`bench/results/m4/sim-model-{t0,t1,c1}.jsonl`。

| policy 版本 | 0 | 5 | 10 | 15 | 20 |
|---|---:|---:|---:|---:|---:|
| 评测平均名次（越小越好） | 4.94 | 4.81 | 4.44 | 4.38 | **3.94** |
| 评测前四率 | 0.38 | 0.50 | 0.62 | 0.62 | **0.69** |
| 评测奖励 | −0.116 | −0.069 | 0.025 | 0.037 | 0.138 |

| 训练步 | 1–5 | 6–10 | 11–15 | 16–20 |
|---|---:|---:|---:|---:|
| rollout 平均名次 | 5.80 | 5.86 | 4.38 | 4.33 |
| rollout 奖励 | −0.340 | −0.346 | 0.004 | 0.034 |
| 非法动作率 | 5.2% | 5.6% | 4.8% | **0** |
| 平均输出长度 (token) | 23.6 | 19.3 | 16.3 | 8.9 |
| 每步轨迹数 | 44.0 | 39.2 | 38.0 | 34.2 |
| 每步 (s) | 67.0 | 63.7 | 60.2 | 51.6 |
| 其中 backward (s) | 45.1 | 44.6 | 43.2 | 39.1 |

对照（同 16 个评测 seed；脚本策略为 50 局）：

| 策略 | 平均名次 | 前四率 | 非法率 |
|---|---:|---:|---:|
| 贪心脚本（买最强、全打出、升级） | 1.66（16 局 1.94） | — | — |
| 随机脚本 | 7.06（16 局 6.88） | — | — |
| 直接结束回合 | 7.80（16 局 7.88） | — | — |
| 基座模型 greedy（v0；训练中同 seed 评测为 4.94，差别来自 MLX 非 batch-invariant 的 greedy 分歧） | 5.06 | 0.38 | 0 |
| 基座模型 温度 1 | 6.38 | 0.12 | 6.4% |
| **GRPO v20 greedy** | **3.94** | **0.69** | 0 |

- 20 次 update 共 1354 s（含 5 次评测约 140 s），生成 11.6k token；训练等数据合计 20 s（第 1 步等首组 8 s，
  第 13/14/19 步 1–8 s：评测与 rollout 同时占着引擎），版本差 ≤ 1，没有组被丢弃、没有组优势全 0。16 局评测名次的标准误约 0.5，v0 → v20 的 1.0 名提升
  约 2 个标准误；rollout 每步只有 4 局、seed 各不相同，逐步噪声大，按 5 步平均看趋势。
- 学到的行为：非法输出从 5% 降到 0，输出从 ~24 token（带解释）收敛到 `<action>N</action>`（~9 token），
  名次从“随机水平附近”向贪心脚本靠拢；离贪心脚本（1.66）仍远 —— 20 步、每步 4 局的数据量很小。
- behavior 与训练端 logprob：逐步 MAE 0.005–0.034、ratio 均值 1 ± 5e-3（同 M3：MLX 按形状选核的非
  batch-invariant，逐位一致是 M6 exact 模式）。
- update 耗时：每步约 20k token（每条轨迹 ~516 token，只有 ~18 个计分）、5–7 个 micro-batch，backward 占
  ~80%（M6 FA2 反向内核；计分 token 这么少时，可只对最后一段做 backward 的前缀共享也在 M6 考虑）。

决策延迟（从提交 prompt 到解析出动作，含媒体编码与 prefill）：

| 场景 | 决策数 | p50 (s) | p95 (s) |
|---|---:|---:|---:|
| 单局（实机形态，c = 1，无训练） | 16 | 0.38 | 1.36（首个决策含预热） |
| 8 局并发，无训练（`sim-model-t0`） | 153 | 1.15 | 1.98 |
| 8 局并发，温度 1（`sim-model-t1`） | 173 | 0.99 | 3.71 |
| 训练中评测（16 局评测 + 4 局 rollout 并发，训练 micro-batch 交错） | ~130–150 / 次 | 2.8–3.5 | 3.9–4.4 |

延迟目标（本里程碑定）：实机决策 p50 ≤ 1.5 s、p95 ≤ 3 s（招募阶段 45 s 起、每回合 ≤ ~10 个决策，加上指针
动画约 0.5 s/条）。实机只跑一局（c = 1），满足；`live --train` 用 η = 0，update 在两局之间进行（一局
10+ 分钟，update ~50 s），训练 micro-batch（每个 ~9 s，占住引擎线程）不会插到实机决策之间。训练中的
模拟器评测超标是 20 路并发 + 训练交错，不影响实机；M6 的 backward 提速与可抢占 micro-batch 会改善它。

```sh
# 模拟对局（脚本基线 / 基座模型）
./target/debug/mini-skydive sim --policy greedy --games 50
./target/debug/mini-skydive sim --policy model --games 16 --temperature 0 --out bench/results/m4/sim-model-t0.jsonl
./target/debug/mini-skydive sim --policy model --games 16 --temperature 1 --out bench/results/m4/sim-model-t1.jsonl
# 在线 RL
./target/debug/mini-skydive train --steps 20 --eval-every 5 --save-every 10 --out bench/results/m4/skydive-grpo
```

注：本机 EDR 会拦截新编译的 release 二进制（启动即 SIGKILL），M4 全部用 dev 构建跑。MLX 固定按 Release
编译、依赖 crate 为 opt-level 3，只有 workspace 自身是 opt-level 1（预处理、模板渲染、调度），所以上面的
延迟略偏保守。

## M5 验收：omni-rl 全模态 GRPO（2026-12-23）

`omni-rl train`：真实 `Qwen/Qwen2.5-Omni-3B`（bf16，只加载 thinker），确定性合成的 AV-QA 四选一（`count` / `pitch`
音频，`sync` 视频 + 音轨；随机水平 0.25），prompt 由 checkpoint 自己的处理器渲染（count/pitch 89–139 token，
sync ~995 token）。QLoRA rank 16、GRPO、η = 1、`max_tokens` 192、截断给 0 奖励、`micro_batch_tokens` 4096。
每 5 版在测试 seed 上 greedy 评测 96 题（每题型 32），末版再评测 384 题（每题型 128）。
原始结果：`bench/results/m5/omni-grpo{,-t07,-rot}/`（`run.json`、`config.json`、`metrics.jsonl`、`evals.jsonl`；
轨迹与 adapter 不入库，下面的训练选项统计来自本地 `trajectories.jsonl`）、`bench/results/m5/eval-{base,grpo-v20,t07-v30,rot-v30}-384.json`。

| run | 配置 | 步数 | 96 题 held-out v0 → 末版（峰值） | 384 题末版 | 墙钟 | 每步 (s) | backward (s) | 峰值 |
|---|---|---:|---|---:|---:|---:|---:|---:|
| 1 | 8 组 × 8、T 1.0、lr 4e-5、无 KL、选项固定 | 20 | 0.312 → 0.375（v15 0.406） | 0.354 | 1742 s | 68–86 | 43–57 | 19.3 GB |
| 2 | 同上，T 0.7 | 30 | 0.302 → 0.385（v5/v25 0.396） | 0.422 | 2538 s | 55–101 | 37–66 | 19.6 GB |
| 3（默认） | 16 组 × 4、T 0.7、lr 2e-5、KL 0.02、**组内选项轮换** | 30 | 0.302 → **0.396**（逐版不降） | 0.380 | 2155 s | 54–78 | 29–43 | 20.2 GB |

基座 384 题 0.333。每步与 backward 是 5 步平均的范围；run 3 已用 M6 的融合注意力反向（见 M6 节），
且多了 KL 参考前向，与 run 1/2 的耗时不能直接比。三次运行训练都从不等数据（wait 0），没有组被丢弃；
behavior vs 训练端 MAE 0.019–0.032，ratio 0.996–1.005。

384 题逐题型（括号里是减去“只靠位置”的随机水平 Σ p(选 X)·p(答案 = X) 后剩下的，位置偏好拿不到它）：

| | count | pitch | sync | sync 格式率 | count 选 A/B/C/D | pitch 选 A/B/C/D | sync 选 A/B/C/D |
|---|---|---|---|---:|---|---|---|
| 标准答案 | | | | | 28/38/32/30 | 44/32/24/28 | 40/33/27/28 |
| 基座 | 0.539（+0.29） | 0.336（+0.08） | 0.125（−0.01） | 0.60 | 58/39/23/8 | 32/27/19/50 | 2/7/33/35 |
| run 1 v20 | 0.406（+0.17） | 0.336（−0.01） | 0.320（+0.01） | 1.00 | 94/22/8/4 | **126/2/0/0** | **124/2/1/1** |
| run 2 v30 | 0.586（+0.34） | 0.344（+0.05） | 0.336（+0.06） | 1.00 | 53/33/30/12 | 71/32/15/10 | 70/30/25/3 |
| run 3 v30 | 0.547（+0.30） | 0.289（+0.04） | 0.305（+0.03） | 1.00 | 58/29/28/13 | 27/26/8/67 | 69/18/17/24 |

训练 rollout 的所选字母（每 10 步合计，A/B/C/D/未作答）：

| | 步 1–10 | 步 11–20 | 步 21–30 |
|---|---|---|---|
| run 2 pitch（选项固定） | 67/30/14/37/12 | 131/35/12/38/0 | 103/40/21/28/0 |
| run 2 sync（选项固定） | 70/38/44/42/30 | 109/51/66/58/12 | 72/59/30/39/0 |
| run 3 pitch（轮换） | 59/42/18/44/25 | 56/70/20/36/6 | 96/55/31/63/3 |
| run 3 sync（轮换） | 52/51/49/54/54 | 60/60/41/51/20 | 47/50/47/45/3 |

**“reward 越训越低”是什么**：run 1/2 的 held-out 在 v5 之后就平了，之后的起伏都在噪声内（96 题标准误约 0.05），
训练奖励按 5 步看是 0.31 / 0.30 / 0.38 / 0.25 / 0.44 / 0.35，同样是噪声。真正的问题是策略先学会格式
（sync 格式率 0.50 → 0.97，早期提升主要来自这里），然后塌到字母 `A`。原因在 GRPO 的组：一旦多数样本都答
`A`，答案不是 `A` 的组全错、优势全 0，没有任何梯度压低 `A`；答案是 `A` 的组却一直奖励它。run 2 训练 rollout 里
pitch 答 `A` 的比例从 42%（步 1–10）升到 61%（步 11–20），输出从 35 token 缩到 18 token。run 1 v20 的 pitch / sync
正确率（43/128、41/128）约等于测试集里答案是 `A` 的题数（44、40），并且把 count 从 0.539 拖到 0.406。框架本身
没问题：ratio 0.996–1.005、MAE 0.02–0.03，选项打乱是正确的 Fisher–Yates。

**修复**：`Tasks::group` 让一个优势组里的样本各自带 prompt 与答案，AV-QA 用它做组内选项轮换（sample `j` 的选项
左移 `j mod 4`，媒体共享）。同组 4 条里正确答案在每个字母下各一次，固定答一个字母的优势之和为 0。同时把组改小、
组数加倍（16 × 4），加 KL 0.02，lr 减半。run 3 训练 rollout 的 sync 选项分布始终均匀；pitch 在步 21–30 有 39%
答 `A`：轮换让固定字母拿不到净优势，但也不惩罚基座带来的位置偏好，它可以随采样噪声漂移。count 不再退化，held-out
96 题单调不降，到 0.396。注意 4 条一组时全对 / 全错的组更多（run 3 有 140/480 个组优势全 0，run 2 是 55/240），
这本身不是塌缩信号。

**还没解决的**：pitch / sync 的训练奖励在随机水平附近（0.24–0.32 / 0.20–0.30），超出位置随机水平的部分只有
0.03–0.06（1 个标准误内）。30 步、每步 64 条，3B 模型没有学到音高比较与音画对齐。held-out 的提升是格式 +
greedy 下的字母偏好（模型分不出时 argmax 落在固定位置），不是感知。下一步的方向是课程学习（更大的音程、更长的段）、
更多步数或更大的组、换 7B。

```sh
HF_HUB_OFFLINE=1 ./target/debug/omni-rl eval --eval-per-kind 128 --out bench/results/m5/eval-base-384.json
HF_HUB_OFFLINE=1 ./target/debug/omni-rl train --fixed-options --group-size 8 --groups-per-step 8 --lr 4e-5 \
  --kl-coef 0 --temperature 1.0 --steps 20 --out bench/results/m5/omni-grpo                 # run 1
HF_HUB_OFFLINE=1 ./target/debug/omni-rl train --fixed-options --group-size 8 --groups-per-step 8 --lr 4e-5 \
  --kl-coef 0 --out bench/results/m5/omni-grpo-t07                                          # run 2
HF_HUB_OFFLINE=1 ./target/debug/omni-rl train --out bench/results/m5/omni-grpo-rot         # run 3（默认）
HF_HUB_OFFLINE=1 ./target/debug/omni-rl eval --eval-per-kind 128 --adapter bench/results/m5/omni-grpo-rot/adapter \
  --out bench/results/m5/eval-rot-v30-384.json
```

注：run 1/2 只保留最后一次存的 adapter（run 1 = v20，run 2 = v30）。release 构建的 `omni-rl` 被本机 EDR 拦截，
同 M4 用 dev 构建（MLX 与依赖 crate 是优化构建）。

## M6 验收：性能（2026-12-23）

同一台机器、同一模型与协议（M0 / M1 / M2 节）。M6 交付两项：注意力反向成为标准 `Backend` 算子并在 MLX 上走融合 VJP，
decode 每步的 logits 一次回读。原始结果：`bench/results/m6/`。

### 注意力反向：`Backend::sdpa_backward`

`sdpa_backward(q, k, v, o, g, scale, mask) -> [dq, dk, dv]` 是 `Backend` 的融合算子，默认实现就是 M2 的分块组合
（`attention::sdpa_backward_composed`），任何后端不用改就有；`Grad<B>` 的 sdpa 规则调它。MLX 覆盖为对
`fast::scaled_dot_product_attention` 做 `mlx_vjp`（`None` / `Causal` 掩码、同一浮点 dtype；`Segments` 或混合 dtype 回退到组合）：
MLX 的融合前向顺带输出 log-sum-exp，再跑分块的 Metal 反向。契约与容差见 `docs/CONTRACTS.md` §1。

单次因果注意力反向（bf16、D 128，10 次平均；`cargo test -p archon-mlx --release --lib -- --ignored --nocapture bench_sdpa_backward`）：

| 头（Hq / Hkv）、L | 融合前向 (ms) | 融合反向 (ms) | 分块组合 (ms) | 加速 |
|---|---:|---:|---:|---:|
| 32 / 8（Qwen3-VL-4B），1537 | 1.30 | **10.3** | 21.7 | 2.1× |
| 16 / 2（Qwen2.5-Omni-3B），1100 | 0.55 | **3.4** | 6.5 | 1.9× |
| 16 / 2，2600 | 1.72 | **12.4** | 27.6 | 2.2× |

组合的 21.7 ms 与 M2 节记录的 22.3 ms 一致。M2 估计融合反向能到约 5 ms，MLX 的 VJP 实际是 10.3 ms（前向的 8 倍），
所以 S4 省下的约是估计的一半。

S4 一次 update（`archon bench train`，同 M2：18 条序列 27,667 token，QLoRA rank 16，GRPO + KL 0.01）。同一天交替跑，
基线临时让 MLX 的 `sdpa_backward` 走默认组合（即 M5 及之前的行为；开关已删除）：

| | update (s)，4 次 | 均值 | backward (s)，4 次 | 均值 | 峰值 (GiB) |
|---|---|---:|---|---:|---:|
| 分块组合（M2–M5） | 82.9 / 82.2 / 80.9 / 83.1 | 82.3 | 55.0 / 53.6 / 54.4 / 53.4 | 54.1 | 6.95–7.20 |
| 融合 VJP（M6） | 74.1 / 75.4 / 76.6 / 76.4 | **75.6** | 46.6 / 46.4 / 49.3 / 47.7 | **47.5** | 7.25–7.42 |

backward −12%，update −8%；loss 相同，grad norm 差 < 0.05%（P / dS 在 bf16 里乘）。融合路径峰值多 0.2–0.3 GiB。M2 节的 77.6 s / 52.3 s 是另一天测的；今天同一份组合基线是 82.3 s / 54.1 s，
比较以同日交替的数字为准。原始结果：`train-s4-text-composed-{1,2}.json`、`train-s4-text-fused-1.json`、`train-s4-text.json`。

反向剖析（`--sequences 6 --steps 1 --profile`，9,223 token，`train-profile-6seq.txt`）：注意力规则 5.1 s → **2.65 s**；
量化 matmul 4.42 s、LoRA linear 4.23 s、GLU 1.61 s、两种 norm 2.03 s 与 M2 同量级（惰性重算前向记在第一个触发它的规则上，
所以各规则之间会互相挪动，端到端以上表为准）。注意力不再是最大的一项；剩下的大头是量化 matmul 的转置与逐层重算前向。

### decode 一步一次回读

之前每个采样行单独 `cast(f32)` 再 `to_vec`，对惰性后端是每请求每步一次 GPU 往返。现在所有采样行拼成一个 f32 矩阵，
与本步的 KV 写入一起 `eval`、一次拷回。进程内引擎 A/B（`archon bench engine --concurrency 1,4,8 --max-tokens 256
--temperature 0`，同一棵树只回退这一段；`engine-readback-ab.md`，新 3 次、旧 2 次交替）：

| c | decode 步 (ms)：旧 → 新 | eval 阶段 (ms)：旧 → 新 | output tok/s：旧 → 新 |
|---:|---|---|---|
| 1 | 11.1–11.7 → 11.0–11.3 | 4.45–4.64 → 4.42–4.56 | 73–77 → 76–78 |
| 4 | 15.4–16.1 → 14.3–15.0 | 6.54–6.74 → 5.75–5.97 | 162–169 → 176–179 |
| 8 | 18.9–19.7 → **17.5–17.7** | 8.50–8.88 → 7.16–7.36 | 212–226 → 235–247 |

c=1 只有一行，不受影响。

### 服务端对比 M0 基线（`archon bench serve`，M0 协议）

| c | TTFT p50 (s)：M1.6 → **M6**（目标 ≤） | decode tok/s/req：M1.6 → **M6**（目标 ≥） | output tok/s：M1.6 → **M6**（目标 ≥） | e2e p50 (s)：M1.6 → M6 |
|---:|---|---|---|---|
| 1 | 0.497 → **0.498** ✅（0.516） | 93.8 → **93.5** ✅（91.4） | 79.7 → **79.4** ✅（76.6） | 3.21 → 3.22 |
| 4 | 1.419 → **1.420** ✅（1.783） | 61.5 ❌ → **63.3** ✅（63.0） | 183.7 → **187.5** ✅（167.2） | 5.57 → 5.45 |
| 8 | 2.362 → **2.348** ✅（3.408） | 42.6 ❌ → **45.1** ❌（47.7） | 245.4 → **255.4** ✅（234.7） | 8.31 → 8.01 |

峰值内存与 M1.6 相同（6.90 / 7.38 / 7.91 GiB）。c=4 的 decode 刚过线（63.3 vs 63.0，在复测波动内）；c=8 的 decode
仍差 5%：默认预算下需要纯 decode 步 ≤ 14.9 ms，现在 17.5 ms，roofline ≈ 14.4 ms（M1 节）。把预算调到 4096
（`archon-b4096.json`）只是换到另一侧：c=4 decode 71.4 但 TTFT 1.916 s ❌，c=8 decode 44.1、TTFT 2.64 s，默认 2048 不变。
对比两家基线：c=8 TTFT 比 vllm-metal 低 31%、吞吐高 9%，单请求 decode 低 5%；c=4 三项都优于两家。

### 没做的（原 M6 范围）

- **`metal-native` 变体 / Metal 4 TensorOps**：MLX 0.33 的 GEMM 与 qmm 已经走 M5 的 Neural Accelerator（bf16 GEMM
  24.5 TFLOP/s，M0 节），prefill 已在这个 roofline 上；手写一套只会重做 MLX 已有的东西。按 plan §3 留给 M7 的可选变体。
- **exact 模式（batch-invariant 内核）**：MLX 按形状选核，逐位一致意味着 token 路径上的每个内核（qmm、注意力、norm）
  都要自己写、并由引擎和训练前向共用。M3–M5 的 RL 运行中 MLX 漂移一直是平的（MAE 0.005–0.034、ratio 1 ± 5e-3），
  importance ratio 会修正它；reference 后端仍是逐位。见 `docs/CONTRACTS.md` §5。
- **投机解码**（可选）：RL rollout 的主负载是批量 decode，批量下投机解码的收益小；c=1 已达标；还要额外的 draft 模型、内存，
  以及让 behavior logprob 仍然来自目标模型。
- **c=8 decode 剩余 3 ms**：GPU 侧采样让下一步不等 CPU（流水化 decode）、KV 写入与 q/k norm + rope 合并、可选 int8 KV。

```sh
cargo test -p archon-mlx --release --lib -- --ignored --nocapture bench_sdpa_backward
HF_HUB_OFFLINE=1 ./target/release/archon bench train --model mlx-community/Qwen3-VL-4B-Instruct-4bit \
  --steps 2 --out bench/results/m6/train-s4-text.json
HF_HUB_OFFLINE=1 ./target/release/archon bench train --model mlx-community/Qwen3-VL-4B-Instruct-4bit \
  --sequences 6 --steps 1 --profile
HF_HUB_OFFLINE=1 ./target/release/archon bench engine --model mlx-community/Qwen3-VL-4B-Instruct-4bit \
  --concurrency 1,4,8 --max-tokens 256 --temperature 0
HF_HUB_OFFLINE=1 ./target/release/archon serve --model mlx-community/Qwen3-VL-4B-Instruct-4bit \
  --port 8011 --max-num-seqs 8 &
./target/release/archon bench serve --url http://127.0.0.1:8011 \
  --model mlx-community/Qwen3-VL-4B-Instruct-4bit --label "archon M6" --concurrency 1,4,8 \
  --extra "$EXTRA" --pid $! --out bench/results/m6/archon.json
```
