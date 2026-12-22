"""mlx-vlm oracle fixtures for MLX-format (e.g. mlx-community 4-bit) checkpoints.

The 4-bit contract (plan decision 6): archon on the quantized weights must
match mlx-vlm on the same weights. Same cases as the HF real-checkpoint
fixtures (`real_cases.py`: synthetic cases + real-media requests continued
greedily by mlx-vlm); text tower truncated to `--layers`. Runs in the
mlx-vlm benchmark venv (not a uv script: mlx-vlm pins its own mlx):

    ~/.cache/nano-areal-bench/venv-mlxvlm/bin/python tools/fixtures/gen_mlx_fixtures.py \\
        --checkpoint <snapshot dir> --layers 4 --out fixtures/hf/qwen3-vl-4b-4bit-l4

`--dtype float32` (default) casts scales/biases and the bf16 vision tower to
f32 so the comparison isolates structure from bf16 rounding.
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path

os.environ.setdefault("MLX_ENABLE_TF32", "0")  # exact f32 GEMMs, like archon-mlx

import mlx.core as mx  # noqa: E402
import mlx_vlm  # noqa: E402
import numpy as np  # noqa: E402
from mlx_vlm.utils import load_model  # noqa: E402

import real_cases  # noqa: E402


def f32(a: mx.array) -> np.ndarray:
    return np.array(a.astype(mx.float32))


def media_kwargs(media: list[dict]) -> dict[str, mx.array]:
    images = [m for m in media if m["modality"] == "image"]
    videos = [m for m in media if m["modality"] == "video"]
    kw = {}
    if images:
        kw["pixel_values"] = mx.array(np.concatenate([m["pixels"] for m in images]))
        kw["image_grid_thw"] = mx.array([m["grid"] for m in images])
    if videos:
        kw["pixel_values_videos"] = mx.array(np.concatenate([m["pixels"] for m in videos]))
        kw["video_grid_thw"] = mx.array([m["grid"] for m in videos])
    return kw


def greedy(model, case: dict, n: int) -> list[int]:
    """`n` argmax tokens after the prompt (full forward per step, no cache)."""
    ids = list(case["ids"])
    for _ in range(n):
        kw = media_kwargs(case["media"])
        res = model(mx.array([ids]), pixel_values=kw.pop("pixel_values", None), **kw)
        ids.append(int(mx.argmax(getattr(res, "logits", res)[0, -1]).item()))
    return ids[len(case["ids"]) :]


def run_case(model, case: dict) -> dict[str, np.ndarray]:
    ids = mx.array([case["ids"] + case["decode"]])
    kw = media_kwargs(case["media"])

    out: dict[str, np.ndarray] = {"input_ids": np.array(ids[0]).astype(np.int32)}
    vision_dtype = model.vision_tower.patch_embed.proj.weight.dtype
    for i, m in enumerate(case["media"]):
        out[f"media.{i}.pixels"] = m["pixels"]
        embeds, deepstack = model.vision_tower(mx.array(m["pixels"]).astype(vision_dtype), mx.array([m["grid"]]))
        out[f"media.{i}.embeds"] = f32(embeds)
        for k, d in enumerate(deepstack):
            out[f"media.{i}.deepstack.{k}"] = f32(d)

    pos, delta = model.language_model.get_rope_index(ids, kw.get("image_grid_thw"), kw.get("video_grid_thw"))
    pos = np.array(pos)
    if pos.ndim == 2:  # text-only: (B, L)
        pos = np.broadcast_to(pos[None], (3, *pos.shape))
    out["position_ids"] = np.ascontiguousarray(pos[:, 0]).astype(np.int32)
    out["rope_delta"] = np.array(delta if delta is not None else 0).reshape(-1)[:1].astype(np.int32)

    res = model(ids, pixel_values=kw.pop("pixel_values", None), **kw)
    out["logits"] = f32(getattr(res, "logits", res)[0])
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", type=Path, required=True)
    ap.add_argument("--layers", type=int, default=4)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--dtype", choices=["float32", "native"], default="float32")
    args = ap.parse_args()

    model = load_model(args.checkpoint, lazy=True)
    lm = model.language_model.model
    lm.layers = lm.layers[: args.layers]
    lm.num_hidden_layers = args.layers
    if args.dtype == "float32":
        model.set_dtype(mx.float32)
    mx.eval(model.parameters())

    cfg_json = real_cases.truncated_config(args.checkpoint, args.layers)
    results = []
    for case in real_cases.build_cases(cfg_json) + real_cases.request_cases(cfg_json):
        if "request" in case:
            case["decode"] = greedy(model, case, real_cases.GREEDY_TOKENS)
        results.append((case, run_case(model, case)))
        print(f"  {case['name']}: {len(case['ids'])} + {len(case['decode'])} tokens")
    real_cases.write_fixture(
        args.out,
        "qwen3_vl",
        cfg_json,
        args.checkpoint,
        dict(
            oracle="mlx-vlm",
            script="tools/fixtures/gen_mlx_fixtures.py",
            mlx_vlm=mlx_vlm.__version__,
            mlx=mx.__version__,
            dtype=args.dtype,
            tf32=os.environ["MLX_ENABLE_TF32"] != "0",
            layers=args.layers,
        ),
        results,
    )


if __name__ == "__main__":
    main()
