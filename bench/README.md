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


## M1 验收：archon（M1.6，2026-12-24）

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
