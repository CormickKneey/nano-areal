# mini-skydive

v0.2 "skydive"（炉石传说酒馆战棋 RL agent）的 Rust 精简版，跑在 archon 上：游戏逻辑（Power.log 解析、合法动作菜单、奖励、确定性模拟器、回放）+ 进程内模型智能体（直连 `EngineHandle`，不走 HTTP）+ 在线 RL（`archon_rl::run`，adapter 每步热切换，**不重启推理**）+ macOS 实机（Power.log tail、截屏、CGEvent 指针）。

游戏逻辑模块不依赖 `archon-*`，随机数使用自带的 SplitMix64，给定 seed 完全确定；`agent` / `live` / `main.rs` 接 archon。

```bash
mini-skydive sim --policy greedy|random|passive|model --games 16      # 模拟对局：名次 / 前四 / 非法率 / 决策延迟
mini-skydive replay --log replay/synthetic-power.log [--policy model] # 录制日志开环回放
mini-skydive train --steps 20 --out runs/skydive                      # 模拟器上在线 RL（GRPO，QLoRA）
mini-skydive live --check                                             # 只报告 TCC 权限 / 显示器 / Power.log
mini-skydive live --dry-run [--train --out runs/live]                 # 实机：tail Power.log，指令只记录不发出
```

模型默认 `mlx-community/Qwen3-VL-4B-Instruct-4bit`（`--model` 可给目录或已在 HF 缓存里的 repo id），`--adapter` 加载 PEFT adapter（如 `train` 输出的 `adapter/`）。

## 模块

| 模块 | 来源（git tag `v0.2`，`nano_areal/battlegrounds/`） | 内容 |
| --- | --- | --- |
| `state` | `power_log.py` 的 `BattlegroundsState` 等 dataclass | `GameState`、`HeroState`、`MinionState`、`HandCard`、`DiscoverOption`、`TimewarpedOffer`、`Phase` |
| `cards` | `cards.py` | 离线 `CardInfo` 小表 + `resolve_card`（日志实体名 → CardID → `Unknown` 兜底） |
| `power_log` | `power_log.py` | 增量 Power.log 解析器 `PowerLogParser` → `GameState` + `LogEvent` |
| `prompt` | `state_prompt.py`（完整移植） | `LegalAction` / `generate_legal_actions` / `number_actions` / `format_state_text` / `build_prompt(_with)` / `parse_decision` / `ParsedDecision` |
| `reward` | `reward.py`（完整移植） | `placement_reward`、`combat_hp_reward`、`combat_delta_reward`、`compute_step_rewards`（γ 折扣）、`turn_bucket`、`build_turn_group_ids` |
| `executor` | `executor.py`（纯逻辑部分） | `Point`、`Command`、`BoardGeometry`（16:10 标定的锚点按窗口宽高比投影，同 #24）、`normalized_to_pixel`、`bezier_path`、`action_to_commands`、`Executor` trait、`DryRunExecutor` |
| `sim` | `agent.py` 的 `DryRunMatchSimulator` | 确定性 8 人迷你对局 `Simulator` |
| `frames` | `duplex.py` | `FrameDiffGate`、`RollingFrameBuffer`、`extract_placement_from_text` |
| `render` | 新增（思路来自 `make_synthetic_jpeg_frame`） | `render_frame(state, w, h) -> RgbImage`，色块式合成截图 |
| `game` | 新增 + `agent.py` 小工具 | `Game` trait、`SimGame`、`ReplayGame`、`recruiting_state_key`、`action_signature`、`filter_suppressed_actions` |
| `rng` | 新增 | `SplitMix64` |
| `baseline` | 新增 | 脚本策略 `greedy` / `random` / `passive`（对照基线） |
| `agent` | `agent.py` 的模型决策循环 + `reward.py` 的分组 | `Prompter`、`Policy`、`play`、`GameFactory` / `SimFactory`、`SkydiveEnv`（`archon_rl::Environment`）、`SkydiveEval`（`Evaluator`） |
| `live` | `power_log.py` 的 tailer、`executor.py` 的 Quartz 执行器、`agent.py` 的 deadman | `FileTail`、`LiveGame`、`ScreenCapture` / `RenderedFrames`、`CgEventExecutor`、`preflight`、`discover_power_log` |

`replay/synthetic-power.log` 是 `scripts/test_battlegrounds.py` 中 `REALISTIC_POWER_LOG`（第一阶段 + 购买/战斗/结算阶段）展开后的字面日志；`replay/discover-choices.log` 是发现选择片段。

## 删除的部分及原因

- `check_log_config`、客户端动画（`PowerTaskList` / `ChoiceCardMgr`）UI 过渡启发式：属于运维/外设，状态正确性不需要（日志发现与 tail 在 `live`）。
- HearthstoneJSON 卡牌缓存下载：mini 版只做离线兜底。
- VM/HTTP executor、窗口探测：v0.3 只支持本机（`live` 的 CGEvent 执行器 + `--region` 指定窗口）。
- `duplex.py` 的 UI grounding、直播流控制、Bilibili、遥测；`playbook.py`、`dataset.py`、`telemetry.py`、`scripts/*`：与核心游戏逻辑无关。
- `mmr_before/after` 字段。

## 模拟器规则（`sim`）

保留 Python 语义：8 张卡池；商店 `min(6, 2 + tier)` 张，属性 `+tier-1`，费用 3；英雄巫妖王 30 血 + 8 护甲，英雄技能 Reborn Rites（0 费，给最左随从复生）；金币 `min(10, 2 + turn)`；升级费用每回合 −1；卖出 +1 金；交换换位；护甲先吸收伤害；战斗差值夹在 ±15；`max_turns`（默认 3）或死亡时结束。

扩展（使名次依赖动作，便于 RL 学习）：

- 7 个 seed 决定的 bot（38 血，skill ∈ [0.35, 0.95)）：每回合以 `skill/2` 概率升级，然后在随机数 < skill 时持续买入（3 金），高水平时从一整轮商店中挑最强的卡。bot 战力 = `Σ(攻 + 血 + 2·(tier−1)) + 2·tier`（有随从时 +2，对应玩家的复生加成）。
- 玩家战力 = `Σ(攻 + 血) + 2·tier + 2·#复生`；按回合轮流对战存活 bot，差值 = `clamp(己方 − 对方 + 噪声[−3,3], ±15)`，输方扣 `|差值|`；其余 bot 两两对战。
- 名次：死亡 → `1 + 存活 bot 数`；bot 全灭 → 1；到达 `max_turns` → `1 + 比玩家强的存活 bot 数`（强度 = 战力 + 有效血量/4）。Python 原版对手是随机数、名次是固定阈值表、死亡即第 8。
- 冻结只保留一回合（与真实游戏一致；Python 版会一直保留）。
- 商店与大厅使用两条独立 PRNG 流，刷新不会改变对手。

50 个 seed 的平均名次（越小越好，`cargo test -- --nocapture` 可见）：

| max_turns | 贪心（买最强、全部打出、用技能、升级） | 随机 | 直接结束回合 |
| --- | --- | --- | --- |
| 3 | 1.36 | 6.92 | 7.66 |
| 8 | 4.38 | 7.34 | 7.54 |

## ReplayGame 决策点

逐行把日志喂给解析器；当 `BLOCK_START` 深度为 0、下一行不是 `tag=` / `Entities[i]=` 续行、状态可行动（招募阶段且有英雄，或有待选发现），且 `recruiting_state_key` 与上一个决策点不同时停下。`act` 只在 `DryRunExecutor` 上记录指令（不改变日志），然后推进到下一个决策点；遇到游戏结束或 EOF 停止，名次取自日志。

## 与 Python 的其他差异

- 正则改为手写匹配器（语义一致，有单元测试）。
- 游戏 id 为确定性的 `bg-<n>` / `bg-sim-<seed>`，而非 UUID。
- 时空酒馆（Timewarped）为简化实现：游戏实体 `BACON_ALT_TAVERN_IN_PROGRESS=1` 时，`SETASIDE` 中 `IS_A_SHOP_CHOICE_CARD=1` 的卡即为报价。
- token 估算用字符启发式 `ceil(chars/3)`，也可通过 `build_prompt_with` 传入任意计数函数。
- `compute_step_rewards` 返回与 steps 对齐的 `Vec<f64>`，而非 `{response_id: reward}` 字典。
- `FrameDiffGate` 输入为 `image::RgbImage`，降采样用 Triangle 滤波；`RollingFrameBuffer` 容量至少为 1（Python 会抛异常）。
- `bezier_path` 的抖动只在显式传入 `SplitMix64` 时出现。

## 模型智能体（`agent`）

- **prompt**：v0.2 的系统提示 + 一帧关键帧（按 `--frame`，默认 448x256 内保持比例缩放，约 112 个视觉 token）+ `build_prompt_with` 的状态/动作菜单文本（用真实 tokenizer 计数，超出 `--max-prompt-tokens` 时按 v0.2 规则裁剪）。
- **决策**：`Policy::decide` 采样一次并解析 `<action>N</action>`；无法解析回退为 END_TURN 并记为非法（v0.2 惩罚生效）。第 `i` 个决策用 seed `mix(seed, i, 0)` 采样，同 seed 对局可复现。
- **奖励**：每个决策一条轨迹，奖励 = 折扣步回报（`compute_step_rewards`：名次 +1…−1、γ = 0.95、战斗血量差、剩金、非法惩罚）；组 id = 回合桶（`bg:early|mid|late`），训练端在桶内跨对局归一，等价 v0.2 的 `build_turn_group_ids`。奖励在进程内由游戏结果计算，模型不能自报。
- **在线 RL**：`SkydiveEnv` 一次 rollout = 同一 seed 的 `--games-per-group` 局（模拟器上并发、实机上串行）；`archon_rl::run` 推理优先地交错生成与训练，每步把新 adapter 热切换进同一引擎；`SkydiveEval` 在固定 seed 上 greedy 评测。

## 实机（`live`）

- **日志**：`FileTail` 增量读取 Power.log（截断/替换后重新开始、跨读取拆开的行与多字节字符都能拼回），`LiveGame` 在日志静默 `quiet`（默认 250 ms）后检查决策点，与 `ReplayGame` 用同一个 `DecisionPoints`，所以实机决策 == 回放决策（测试逐条对拍）。动作没有改变状态时 `redecide` 后重新给出；开局后日志静默超过 `deadman`（默认 180 s）判为弃局（无名次、不进训练）。
- **帧**：`screencapture -x -R` 截取 `--region`（默认主显示器）；`--dry-run` 用合成渲染帧。
- **执行器**：`CgEventExecutor` 用 `CGEventPost` 发鼠标事件（贝塞尔轨迹），用户移动鼠标时中止当前批次。
- **权限**：事件需要“辅助功能”，截屏需要“屏幕录制”；`live --check` 只读报告、不弹窗。权限授予的是启动进程（终端或签名后的二进制）。
- **注意**：自动操作商业在线游戏可能违反其服务条款，实机模式只在你自己的账号与风险判断下使用；默认推荐 `sim` / `replay` / `--dry-run`。
- **在线训练**：`live --train --out runs/live` 每 4 局 update 一次，η = 0 —— update（约 50 s）在两局之间进行，等出现 `waiting for a match` 再开下一局，训练不会插到实机决策之间。
- **企业终端安全**：部分受管 Mac 上的 EDR 会拦截新编译的未公证可执行文件（启动即 SIGKILL）。遇到时用自己的开发者证书签名（`codesign -f -s "Apple Development: …" target/release/mini-skydive`）或交给管理员放行，不要尝试绕过。

## 结果（M5 Pro，真实 4bit Qwen3-VL-4B）

模拟器上 20 次在线 update（每次 4 局，`train --steps 20 --eval-every 5`）：16 局 greedy 评测的平均名次 4.94 → **3.94**、前四率 0.38 → **0.69**；rollout 非法输出 5% → 0，输出收敛为 `<action>N</action>`。脚本基线：贪心 1.66 / 随机 7.06 / 直接结束回合 7.80。单局决策延迟 p50 0.38 s / p95 1.36 s，8 局并发 1.15 / 1.98 s。完整表格、命令与原始数据见 [`bench/README.md`](../../bench/README.md) M4 节与 `bench/results/m4/`。

## 测试

```bash
cargo test -q -p mini-skydive        # 游戏逻辑 + 模型智能体（tiny fixture，reference 后端）
cargo clippy -p mini-skydive --all-targets -- -D warnings
```

`tests/agent.rs`：
- 模型对局按 seed 可复现，奖励与 v0.2 规则一致；
- `SkydiveEnv` 在线训练 2 步，adapter 热切换后 v0 / v2 评测；
- 实机 `LiveGame`（脚本化日志突发）的决策 == `ReplayGame`；
- `LiveGame` 读正在增长的文件（写线程在行中间切开突发）；
- `FileTail` 的截断与替换。
