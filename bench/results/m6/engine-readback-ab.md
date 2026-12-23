# M6 engine A/B: per-row logits readback vs single readback

Qwen3-VL-4B-Instruct-4bit, bf16, 1280x720 image + 896-token prompt, 256 greedy tokens,
`archon bench engine --concurrency 1,4,8 --max-tokens 256 --temperature 0`, M5 Pro 24 GB.
Same tree; the baseline reverts only the readback hunk in `archon-engine/src/engine.rs`.
Runs were back to back: new, new, baseline, baseline, new.

## Single readback (M6)

| c | prompt | TTFT p50 (s) | decode tok/s/req | output tok/s | step ms (decode) | schedule | encode | build | eval | sample | peak GiB |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 896 | 0.473 | 88.8 | 76.5 | 11.27 | 0.00 | 0.65 | 7.74 | 4.53 | 0.14 | 5.75 |
| 4 | 896 | 2.010 | 66.7 | 175.6 | 14.99 | 0.00 | 2.72 | 13.71 | 5.97 | 0.28 | 5.75 |
| 8 | 896 | 2.888 | 46.6 | 244.6 | 17.73 | 0.00 | 5.29 | 19.39 | 7.24 | 0.40 | 5.75 |
| 1 | 896 | 0.480 | 88.1 | 75.9 | 11.34 | 0.00 | 0.65 | 7.81 | 4.56 | 0.15 | 5.75 |
| 4 | 896 | 2.004 | 67.6 | 177.3 | 14.79 | 0.00 | 2.69 | 13.58 | 5.95 | 0.25 | 5.75 |
| 8 | 896 | 3.127 | 45.8 | 235.1 | 17.74 | 0.00 | 5.52 | 20.35 | 7.36 | 0.40 | 5.75 |
| 1 | 896 | 0.463 | 90.7 | 78.2 | 11.03 | 0.00 | 0.63 | 7.59 | 4.42 | 0.15 | 5.75 |
| 4 | 896 | 2.071 | 69.8 | 178.9 | 14.32 | 0.00 | 2.84 | 13.40 | 5.75 | 0.26 | 5.75 |
| 8 | 896 | 2.858 | 47.1 | 247.3 | 17.52 | 0.00 | 5.20 | 19.20 | 7.16 | 0.40 | 5.75 |

## Per-row readback (M1–M5 baseline)

| c | prompt | TTFT p50 (s) | decode tok/s/req | output tok/s | step ms (decode) | schedule | encode | build | eval | sample | peak GiB |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 896 | 0.479 | 90.0 | 77.3 | 11.11 | 0.00 | 0.64 | 7.69 | 4.45 | 0.15 | 5.75 |
| 4 | 896 | 2.126 | 64.8 | 169.0 | 15.43 | 0.00 | 2.78 | 13.98 | 6.54 | 0.28 | 5.75 |
| 8 | 896 | 3.158 | 43.4 | 226.2 | 18.91 | 0.00 | 5.53 | 20.50 | 8.50 | 0.42 | 5.75 |
| 1 | 896 | 0.520 | 85.5 | 73.1 | 11.70 | 0.00 | 0.66 | 8.22 | 4.64 | 0.16 | 5.75 |
| 4 | 896 | 2.211 | 62.3 | 162.5 | 16.05 | 0.00 | 2.91 | 14.56 | 6.74 | 0.30 | 5.75 |
| 8 | 896 | 3.474 | 41.4 | 212.2 | 19.68 | 0.00 | 6.09 | 21.87 | 8.88 | 0.41 | 5.75 |

Per-phase columns are ms per step averaged over all steps (prefill chunks included); the
"step ms (decode)" column is decode-only steps. c=1 has one row, so it is unchanged within noise.
At c=8 the decode step drops 18.9–19.7 → 17.5–17.7 ms and `eval` 8.5–8.9 → 7.2–7.4 ms: the
per-row bf16→f32 cast and its separate `eval` were one GPU round trip per request per step.
