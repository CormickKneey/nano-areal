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

