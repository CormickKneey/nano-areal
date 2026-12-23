# omni-rl

Qwen2.5-Omni 全模态 RL，跑在 archon 上：确定性合成的音频 / 音视频选择题（可验证奖励），用 checkpoint 自己的处理器渲染（Whisper log-mel、视频帧、视频音轨按 TMRoPE 2 s 块交错），在同一进程里采样 + QLoRA GRPO + adapter 热切换。只训 Thinker（文本输出），Talker 不参与。

```bash
omni-rl gen --out /tmp/avqa [--model Qwen/Qwen2.5-Omni-3B]   # 导出任务：<id>.wav、sync 每段首帧 PNG、tasks.jsonl（给 --model 时含 prompt token 与媒体网格）
omni-rl eval [--adapter runs/omni/adapter] [--eval-per-kind 128] [--out eval.json]   # 测试 seed 上逐题型 greedy 正确率
omni-rl train --out runs/omni                                # GRPO（QLoRA，默认 30 步、16 组 × 4、组内选项轮换），每 5 版评测、每 10 版存 adapter
```

模型默认 `Qwen/Qwen2.5-Omni-3B`（`--model` 可给目录或已在 HF 缓存里的 repo id；bf16，只加载 thinker：语言塔 + 视觉塔 + 音频编码器），`--backend reference` 用 CPU oracle（只适合 tiny fixture）。

## 任务（`tasks` / `synth`）

任务是 `(题型, seed, SynthConfig)` 的纯函数（SplitMix64，无文件、无网络）。训练 seed 从 0 开始，测试 seed 从 1 000 000 开始。

| 题型 | 模态 | 内容 | prompt token（3B） |
| --- | --- | --- | ---: |
| `count` | 音频 | 噪声里 1–5 声同音高的哔声（0.15–0.25 s，间隔 0.25–0.5 s）：有几声？ | 89–139 |
| `pitch` | 音频 | 三个 0.4 s 纯音（不同音高至少相差 4 个半音；1/6 的片段三个音相同）：哪个最高？ | 89–139 |
| `sync` | 视频 + 音轨 | 三种纯色各 2 s（448x224、2 fps），音轨上一声 0.3 s 哔声（不跨段边界）：哔声响时屏幕是什么颜色？第四个选项是没出现过的颜色 | ~995（视频 768 + 音频 150） |

- `sync` 的每段正好是一个 TMRoPE 块（448x224 是 Omni 视频的最小尺寸，每个时间 patch 128 token），哔声的音频 token 紧挨着同一时段的视频 token —— 必须同时用两种模态、并且按时间对齐才能答对。
- 选项顺序由 seed 决定；`tests/tasks.rs` 只从信号本身（包络数脉冲、过零率测频、哔声所在帧的颜色）**重新推出答案**，与生成器的标注逐题对比（每题型 240 个 seed），并检查确定性、选项互异、答案字母均衡。
- 奖励：`ChoiceWithPicks` = `archon_rl::ChoiceMatch`（最后一个 `<answer>X</answer>` 是正确字母得 1，否则 0；截断给 0），另外记录选了哪个字母（`pick_A..D`），用来盯住位置塌缩。奖励在进程内计算。

## prompt 选择

默认指令为 “First describe what you hear and see, then answer with the option's letter in <answer> </answer> tags.”（`--instruction` 可改），`max_tokens` 192。基座模型的 greedy 评测（每题型 32 题）：

| 指令 | 正确率 | 格式率 |
| --- | ---: | ---: |
| 只要求 `<answer>` 字母 | 0.031 | 0.062 |
| **先描述再作答（默认）** | 0.281 | 0.812 |

只要求字母时，Qwen2.5-Omni-3B 几乎总是直接说出选项内容而不带标签，奖励信号几乎全 0；先描述再作答时 81% 的输出可解析，并且描述是它把选择建立在听到 / 看到的内容上的地方（`count` 尤其依赖描述，见下）。原始数据：`bench/results/m5/eval-base{,-answer-only}.json`。

## 结果（M5 Pro，真实 Qwen2.5-Omni-3B）

三次 GRPO（QLoRA rank 16、η = 1、`max_tokens` 192、截断给 0），每 5 版在 96 道测试题（每题型 32）上 greedy 评测，末版再测 384 题（每题型 128）。原始数据：`bench/results/m5/omni-grpo{,-t07,-rot}/`、`bench/results/m5/eval-*-384.json`；完整分析见 `bench/README.md` M5 节。

| run | 配置 | 96 题 held-out，v0 → 每 5 版 | 384 题末版（基座 0.333） |
| --- | --- | --- | ---: |
| 1 | 8 组 × 8、T 1.0、lr 4e-5、无 KL、选项顺序固定，20 步 | 0.312 → 0.365 / 0.375 / 0.406 / 0.375 | 0.354 |
| 2 | 同上，T 0.7，30 步 | 0.302 → 0.396 / 0.385 / 0.365 / 0.354 / 0.396 / 0.385 | 0.422 |
| **3（默认）** | 16 组 × 4、T 0.7、lr 2e-5、KL 0.02、组内选项轮换，30 步 | 0.302 → 0.323 / 0.323 / 0.323 / 0.354 / 0.385 / 0.396 | 0.380 |

384 题逐题型。括号里是正确率减去“只靠位置”的随机水平（Σ 选某字母的比例 × 标准答案是该字母的比例）后剩下的部分，位置偏好拿不到它：

| | count | pitch | sync | sync 格式率 | pitch 选 A/B/C/D | sync 选 A/B/C/D |
| --- | --- | --- | --- | ---: | --- | --- |
| 基座 | 0.539（+0.29） | 0.336（+0.08） | 0.125（−0.01） | 0.60 | 32/27/19/50 | 2/7/33/35 |
| run 1 v20 | 0.406（+0.17） | 0.336（−0.01） | 0.320（+0.01） | 1.00 | 126/2/0/0 | 124/2/1/1 |
| run 2 v30 | 0.586（+0.34） | 0.344（+0.05） | 0.336（+0.06） | 1.00 | 71/32/15/10 | 70/30/25/3 |
| run 3 v30 | 0.547（+0.30） | 0.289（+0.04） | 0.305（+0.03） | 1.00 | 27/26/8/67 | 69/18/17/24 |

标准答案字母：count 28/38/32/30、pitch 44/32/24/28、sync 40/33/27/28；每题型 128 题的标准误约 0.04。

- **held-out 的上升主要来自格式，不是感知。** sync 格式率 0.60 → 1.00 贡献了大部分提升。pitch / sync 超出位置随机水平的部分在 1 个标准误以内：30 步内没有学到音高比较与音画对齐。count 是基座本来就会的（+0.29），run 2 / 3 保住了它。
- **选项顺序固定时，策略会塌到一个字母**（run 1 / 2 的“reward 越训越低”）。一旦多数样本都答 `A`，答案不是 `A` 的组全错、优势全 0，没有任何梯度压低 `A`；答案是 `A` 的组却一直奖励它。run 2 的训练 rollout 里 pitch 答 `A` 的比例从 42%（步 1–10）升到 61%（步 11–20）。run 1 v20 的 pitch / sync 正确率约等于测试集里标准答案为 `A` 的比例。
- **组内选项轮换（`AvQaTasks::group`，训练默认；`--fixed-options` 关闭）。** 同组 4 条样本看到的选项依次轮转 `j mod 4` 位，正确答案在每个字母下各出现一次，于是“永远答某个字母”在组内拿到的优势之和为 0。run 3 训练 rollout 的 sync 选项分布始终均匀（最后 10 步 47/50/47/45），count 也保住了；pitch 后期仍有 39% 答 `A`（轮换不奖励位置偏好，但也不惩罚它）。但 greedy 评测仍有字母偏好：模型分不出选项时，argmax 会落在固定位置。pitch / sync 的训练奖励一直在随机水平附近（0.24–0.32 / 0.20–0.30）：答对基本靠猜，优势大多是噪声，30 步内 GRPO 没有学出感知。
- 耗时（run 3）：30 步 2155 s（含 7 次评测），每步 54–78 s（backward 29–43 s，已用 M6 的融合注意力反向），进程峰值 20.2 GB；behavior 与训练端 logprob 的 MAE 0.019–0.026，ratio 1 ± 2.2e-3。
- 未做：课程学习（pitch 先用更大的音程、sync 先用更长的段）、更多步数或更大的组、换用 7B。

```bash
omni-rl train --out runs/omni                                  # run 3 的配置（默认）
omni-rl train --fixed-options --group-size 8 --groups-per-step 8 --lr 4e-5 --kl-coef 0 --steps 20 --temperature 1.0 --out runs/omni-fixed   # run 1
omni-rl eval --eval-per-kind 128 --adapter runs/omni/adapter --out eval.json
```

## 测试

```bash
cargo test -q -p omni-rl     # 任务标注 / prompt 布局 / tiny Omni 上在线 RL（reference 后端，on-policy 逐位一致）
cargo clippy -p omni-rl --all-targets -- -D warnings
```

`tests/tasks.rs`：
- 任务确定、选项互异、答案字母均衡，答案从信号重新推出；
- `sync` 的段与 TMRoPE 块对齐（12 帧、448x224、6 s）；
- tiny Omni 处理器上的 prompt：音频占位符、视频音轨按块交错；
- 逐题型评测的合并按题量加权；
- 组内选项轮换：同组 4 条的正确答案落在 4 个不同字母上、媒体共享，轮换 0 就是原题；`pick_*` 记录所选字母；
- `SingleTurn` 跑 `AvQaTasks` 轮换的组（玩具奖励）+ `PerKindEval`，在 tiny Omni fixture 上在线训练（reference 后端，训练端 logprob == behavior logprob 逐位）。
