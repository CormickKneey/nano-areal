# skydive — Hearthstone Battlegrounds online RL agent

`skydive` is a Python agent that plays Hearthstone Battlegrounds and learns from
it online. It is the Battlegrounds agent from nano-areal v0.2, moved into its own
package. It now trains against the **archon** runtime: one Rust process that
serves the policy (a Qwen3-VL base model plus a LoRA adapter) through an
OpenAI-compatible API, records the policy's own requests, trains the LoRA on the
episodes the agent rewards, and hot-swaps the new weights in automatically.

This package does not use torch, MLX or a proxy. It plays matches, scores them,
and reports the rewards back to archon over HTTP.

```
skydive/
  agent.py        BattlegroundsAgent: plays one match per run(), returns {response_id: reward}
  archon.py       archon header constants + ArchonClient (/v1/rl/groups|discard|status)
  base.py         AgentBase (episode runner against an OpenAI-compatible /v1 endpoint)
  duplex.py       full-duplex video perception, barge-in, visual UI grounding
  executor.py     VM / local / dry-run action executors (AppKit imported lazily)
  power_log.py    Power.log tailer + game state parser
  reward.py       placement/step rewards, discounted returns, turn-bucket group ids
  state_prompt.py, cards.py, playbook.py, dataset.py, telemetry.py
scripts/
  run_bg_online_rl.py      online RL driver (archon)
  bg_smoke_check.py        read-only preflight (Hearthstone, UTM, Power.log, archon)
  bg_vm_executor.py, build_bg_executor_app.py, bg_utm_guest_setup.sh   VM executor
  bg_vm_powerlog_mirror.py, bg_live_view_relay.py, bg_stream_live.py,
  bg_stream_youtube.sh, export_bg_sft_dataset.py
tests/test_battlegrounds.py
```

## Install

```bash
cd agent/battlegrounds/python
uv venv -p 3.13 .venv              # Python >= 3.12
uv pip install --python .venv/bin/python -e '.[dev]'
# optional extras:
#   mac   - pyobjc (AppKit/Quartz) for the local macOS executor and window capture
#   relay - websockets for scripts/bg_live_view_relay.py
uv pip install --python .venv/bin/python -e '.[dev,mac,relay]'
```

The runtime dependencies are `openai`, `httpx`, `numpy` and `pillow`.

## Running

Start archon in training mode, then start the driver and point it at archon.
Training hyper-parameters such as `--loss`, `--lr`, `--kl-coef`, `--rank`,
`--groups-per-step` and `--max-offpolicyness` are all archon flags.

```bash
# 1. archon: inference + online LoRA training in one process
archon serve --model <Qwen3-VL dir> --train --out runs/bg \
    --train-temperature 0.7 --groups-per-step 4 --generation-config none
#   --resume              continue the policy saved in runs/bg/adapter (same version)
#   --init-adapter DIR    start from a PEFT LoRA adapter (e.g. an SFT one) at version 0
#   --api-key KEY         require `Authorization: Bearer KEY` (driver: --archon-api-key / $ARCHON_API_KEY)

# 2. driver: plays matches and submits one group per match
python scripts/run_bg_online_rl.py --mode vm --archon-url http://127.0.0.1:8000 \
    --vm-url http://<vm-ip>:8765 --vm-token <token> --power-log <shared Logs dir> \
    --duplex --multimodal-train
```

Driver modes (`--mode`):

| mode | executor | game state |
| --- | --- | --- |
| `dry-run` | simulated (no clicks) | synthetic matches (`--dry-run-turns`, `--seed`) |
| `vm` | HTTP executor in a macOS UTM guest (`bg_vm_executor.py`, `--vm-url/--vm-token`) | the guest's Power.log, shared to the host (`--power-log`) |
| `local` | AppKit/Quartz on this Mac (`.[mac]` extra) | local Power.log |

Each match goes through these steps:

1. `BattlegroundsAgent.run(...)` plays the match against archon's `/v1`.
2. Each decision gets a per-step discounted return, and the returns are evenly
   subsampled to `--max-trajs-per-match`. The subsampling keeps a contrast of
   high and low rewards.
3. The kept decisions are sent to `POST /v1/rl/groups` as **one group**,
   using group ids `bg:early|mid|late`.
4. The decisions that were not kept, plus any orphan calls, go to
   `POST /v1/rl/discard`.

archon takes one optimizer step every `--groups-per-step` matches.

After each match the driver polls `GET /v1/rl/status` and logs every new step
to stdout. If Supabase telemetry is configured, it also writes the step to
`bg_training_steps`. `--wait-final-step-s` waits for the last step before
exiting. `--max-matches 0` runs forever. `SIGINT`/`SIGTERM` stop the loop
gracefully. In live modes the running match also receives the stop event.

`python scripts/bg_smoke_check.py --archon-url http://127.0.0.1:8000` checks the
setup without changing anything:

- Hearthstone, UTM, `log.config` and Power.log.
- archon's `/health` and `/v1/models`.

## archon protocol (what the agent relies on)

`POST /v1/chat/completions` (OpenAI) accepts these request headers:

| header | values | meaning |
| --- | --- | --- |
| `x-archon-adapter` | `base` | generate with the base weights (LoRA off) |
| `x-archon-record` | `0` / `false` | never train on this request |
| `x-archon-episode` | id | optional multi-turn episode tag (unused: each BG decision is recorded under its `chatcmpl-...` id) |

Any other value of these headers gets HTTP 400.

Rules for the agent's requests:

- **Temperature must equal archon's `--train-temperature`.** archon trains only
  on requests sampled at that temperature (driver `--temperature`, default 0.7).
  Requests at any other temperature, greedy ones included, are served but not
  recorded.
- **No sampling penalties.** archon rejects `repetition_penalty`,
  `presence_penalty` and `frequency_penalty` with 400, because they distort the
  behavior logprobs. The agent defaults `repetition_penalty` to `1.0` and sends
  it only when you change it, which archon will then reject.
- **Base-model UI grounding.** The duplex visual UI grounding calls (popups,
  button and target localization) send `x-archon-adapter: base` and
  `x-archon-record: 0`. They are the only agent calls that never become
  rewarded decisions, so archon does not keep them open waiting for a reward.
- **Failed decisions are discarded.** A policy decision can fail before it is
  rewarded, for example when its action errors or the match aborts. These
  decisions are tracked in `agent.policy_response_ids`, and the driver releases
  them with `/v1/rl/discard`.
- The `model` field is ignored, because archon serves a single model. The driver
  sends `--model-name`, which defaults to the first id from `GET /v1/models`.
- Images are inline `data:` URLs, so `--allowed-local-media-path` is not needed.

RL API (same server, same `Authorization: Bearer` key):

- `POST /v1/rl/groups`
  - Request: `{"task": "battlegrounds", "episodes": [{"id", "reward", "group"}]}`.
  - Response: `{"trajectories", "missing", "version"}`.
  - The call closes the episodes and queues them as one training group. It
    **blocks** while the trainer queue is full (`--max-queued-groups`).
  - Errors: 400 on duplicate ids, non-finite rewards, or mixed use of
    `advantage`. The agent never sends `advantage`. 503 once training is over.
  - `missing` lists ids that archon did not record: base-weight, opted-out,
    wrong temperature, unknown, or evicted.
- `POST /v1/rl/discard`: `{"ids": [...]}` returns `{"discarded": n}`.
- `GET /v1/rl/status` returns these fields:
  - `version` and `steps`.
  - `last_step`: `groups`, `trajectories`, `reward_mean`, `step_s`, and
    `train.loss.{loss,kl}`.
  - `queued` and `open_episodes`.
  - `recorder` counters and `submitted` counters.

`skydive.archon.ArchonClient(base_url, api_key=None, http_client=None)` wraps
these endpoints: `submit_group`, `discard`, `status`, `health` and `models`.
Use `.openai_base_url` (`{root}/v1`) for the OpenAI client. HTTP failures raise
`ArchonError`, which includes the status code and response body.

## Notes

- **Matches per update**: one match is one group, and archon's
  `--groups-per-step N` trains on N matches per optimizer step.
  `--max-offpolicyness` (default 1) bounds how many policy versions old a
  sample may be.
- **Training is asynchronous.** `submit_group` returns once the group is queued.
  The driver credits training steps to matches in the order they were
  submitted (FIFO). If several steps finish between two polls, only the last
  step's metrics can be seen.
- **`--algorithm` is only a telemetry label.** Keep it consistent with archon's
  `--loss` (`grpo`, `drgrpo`, `cispo` or `gspo`).
- **Memory.** archon keeps every recorded but unrewarded episode in memory,
  including its prompt's images, until the episode is submitted, discarded or
  evicted. At most `--max-open-episodes` (default 1024) are kept, and the oldest
  are evicted first. The driver discards everything it does not submit, but a
  driver crash in the middle of a match leaves those episodes open until they
  are evicted.
- **Truncation.** By default archon gives reward 0 to completions cut off at
  `max_tokens` (`--max-output-tokens`, default 150). Pass `--keep-truncated` to
  keep their reward.
- Training metrics, trajectories and the adapter go to archon's `--out` run
  directory. The driver's `--output` directory holds the SFT dataset recorder
  and the playbook.

## Tests

```bash
.venv/bin/pytest -q
.venv/bin/ruff check .
```

The tests use an in-process fake archon (`_FakeArchon` in the test file) that
serves chat completions and `/v1/rl/*`, follows archon's recording rules, and
rejects sampling penalties. For an end-to-end check against the real server:

```bash
# repo root
cargo build -p archon-cli
./target/debug/archon serve --model fixtures/tiny-qwen3-vl --backend reference --dtype f32 \
    --generation-config none --port 18440 --train --out <run dir> \
    --train-temperature 0.7 --groups-per-step 1 --keep-truncated
# agent/battlegrounds/python
.venv/bin/python scripts/run_bg_online_rl.py --mode dry-run --archon-url http://127.0.0.1:18440 \
    --max-matches 2 --dry-run-turns 2 --wait-final-step-s 300 --output <out dir>
curl -s http://127.0.0.1:18440/v1/rl/status   # steps >= 1, recorder.recorded > 0
```
