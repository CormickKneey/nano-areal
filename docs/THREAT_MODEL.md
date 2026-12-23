# Threat model

archon is a single-user, single-machine runtime: one process serves a model,
trains it and (in `mini-skydive live`) drives the local pointer. This file
lists what it trusts, what it does not, and the controls in place.

## Assets

- The machine's input devices and screen (`mini-skydive live`).
- Local files: checkpoints, adapters, run directories, Power.log.
- The policy itself: its reward signal and the adapters it produces.
- GPU time and memory of a shared 24–32 GB machine.

## Trust boundaries

| Boundary | Trusted | Untrusted |
|---|---|---|
| HTTP API (`archon serve`) | the operator who started it | every request body, header and media reference |
| Model output | — | every completion (it is parsed, never executed) |
| Agents (dsh / SDK clients via the API) | — | their claims about rewards or episodes |
| Checkpoints / adapters | files the operator points at | — (loaded as safetensors + JSON only) |
| Game log (live) | — | its contents (parsed by a hand-written matcher) |

## Threats and controls

**HTTP API**
- Binds `127.0.0.1` by default; `--api-key` (Bearer or `x-api-key`,
  length-checked comparison without early exit) for anything wider.
- Request bodies are capped (`max_body_bytes`, 64 MiB); media items by
  `MediaPolicy` (32 MiB per item, 768 frames, 30 s fetch timeout).
- SSRF: remote http(s) media is off unless `--allow-remote-media`.
- Local file disclosure: local media paths are off unless
  `--allowed-local-media-path DIR`; paths are canonicalized and must stay
  under `DIR` (symlinks out of it are rejected).
- No admin routes: adapters are swapped by the in-process trainer, not over
  HTTP.
- Fail-closed: a template/token-id or usage mismatch is an error, never a
  silently different prompt.

**Reward integrity (RL)**
- Rewards are computed in-process from the decoded completion or the game
  result (`Reward`, `compute_step_rewards`); an agent or client cannot report
  its own reward.
- Episodes recorded over HTTP (`x-archon-episode`) only group requests; the
  recorded tokens are the ones the engine served, so a client cannot inject
  tokens or logprobs it did not receive.
- Off-policy data is bounded by the staleness filter (η).

**Model output**
- Completions are parsed (`<action>N</action>`, `<answer>…</answer>`, hermes
  tool calls) against a closed set; nothing is evaluated or executed.
  An unparseable action falls back to END_TURN and is penalized.

**Pointer and screen (`mini-skydive live`)**
- Only the actions in the legal-action menu can be executed, mapped to
  pointer paths inside the game window (`--region`); no keyboard input.
- A batch of pointer events stops as soon as the user moves the mouse.
- `--dry-run` records commands without posting; `--check` reports
  permissions without prompting.
- macOS TCC gates both capabilities (Accessibility for events, Screen
  Recording for capture); they are granted to the launching process by the
  user.
- A silent log (deadman, 180 s) abandons the match instead of acting blind.
- Automating a commercial online game may violate its terms of service; the
  live mode is opt-in and documented as such.

**Supply chain and local code execution**
- Weights and adapters are safetensors + JSON (no pickle); checkpoints are
  read from a directory or the local HF hub cache — archon itself does not
  download.
- Managed Macs may run endpoint security that blocks freshly built, unsigned
  binaries; sign with your own developer identity or ask the administrator.
  Do not work around it.

## Out of scope

Multi-tenant isolation (one process, one operator), side channels between
GPU users, and attackers with local code execution as the same user.
