# /// script
# requires-python = ">=3.11"
# dependencies = [
#   "transformers==5.27.*",
#   "torch==2.16.*",
#   "safetensors>=0.6",
#   "numpy>=2",
#   "pillow==13.*",
# ]
# ///
"""Generate golden fixtures from HF transformers.

The fixtures are the "twin" of the specification: random tiny models whose
outputs the Rust backends must reproduce. Run from the repo root:

    uv run tools/fixtures/gen_fixtures.py [--out fixtures]

Outputs `fixtures/<name>/{config.json, model.safetensors, case_*.safetensors,
MANIFEST.json}`. MANIFEST.json records generator versions, case metadata and
sha256 of every file; regenerate only when the fixture contract changes.

Real-checkpoint mode (f32 HF eager on a real checkpoint, text tower truncated
to `--layers`, full vision tower; cases from `real_cases.py`; the manifest
points at the checkpoint instead of copying it):

    uv run tools/fixtures/gen_fixtures.py --checkpoint <snapshot dir> \
        --layers 4 --out fixtures/hf/qwen3-vl-4b-l4
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import platform
from pathlib import Path

import numpy as np
import safetensors.torch
import torch
import transformers
from transformers import Qwen3VLConfig, Qwen3VLForConditionalGeneration

SEED = 20261222
VISION_START, VISION_END, IMAGE, VIDEO = 498, 499, 500, 501
TEXT_VOCAB = 400  # ordinary text ids are drawn from [0, TEXT_VOCAB)


def tiny_qwen3_vl_config() -> Qwen3VLConfig:
    return Qwen3VLConfig(
        text_config=dict(
            vocab_size=512,
            hidden_size=96,
            intermediate_size=192,
            num_hidden_layers=3,
            num_attention_heads=4,
            num_key_value_heads=2,
            head_dim=32,
            hidden_act="silu",
            rms_norm_eps=1e-6,
            max_position_embeddings=4096,
            rope_parameters=dict(
                rope_type="default", rope_theta=5_000_000.0, mrope_section=[6, 5, 5], mrope_interleaved=True
            ),
        ),
        vision_config=dict(
            depth=4,
            hidden_size=64,
            intermediate_size=128,
            num_heads=4,
            patch_size=8,
            temporal_patch_size=2,
            spatial_merge_size=2,
            in_channels=3,
            out_hidden_size=96,
            num_position_embeddings=64,
            deepstack_visual_indexes=[1, 2],
            hidden_act="gelu_pytorch_tanh",
        ),
        image_token_id=IMAGE,
        video_token_id=VIDEO,
        vision_start_token_id=VISION_START,
        vision_end_token_id=VISION_END,
        tie_word_embeddings=True,
    )


@torch.no_grad()
def reinit(model: torch.nn.Module, gen: torch.Generator) -> None:
    """Larger-than-default random weights so every path moves the logits."""
    for name, p in model.named_parameters():
        shape = p.shape
        if name.endswith("embed_tokens.weight"):
            v = torch.randn(shape, generator=gen) * 0.3
        elif name.endswith("pos_embed.weight"):
            v = torch.randn(shape, generator=gen) * 0.5
        elif "norm" in name and name.endswith("weight"):
            v = 1.0 + 0.1 * torch.randn(shape, generator=gen)
        elif name.endswith("bias"):
            v = 0.1 * torch.randn(shape, generator=gen)
        else:
            fan_in = math.prod(shape[1:])
            v = torch.randn(shape, generator=gen) / math.sqrt(fan_in)
        p.copy_(v)


def text(gen: torch.Generator, n: int) -> list[int]:
    return torch.randint(0, TEXT_VOCAB, (n,), generator=gen).tolist()


def build_case(gen: torch.Generator, cfg: Qwen3VLConfig, parts: list) -> dict:
    """parts: ints (text run length) or ("image", (t,h,w)) / ("video", (t,h,w))."""
    vc = cfg.vision_config
    m2 = vc.spatial_merge_size**2
    patch_dim = vc.in_channels * vc.temporal_patch_size * vc.patch_size**2
    ids: list[int] = []
    media = []
    for part in parts:
        if isinstance(part, int):
            ids += text(gen, part)
            continue
        kind, (t, h, w) = part
        pixels = torch.randn((t * h * w, patch_dim), generator=gen)
        media.append(dict(modality=kind, grid=[t, h, w], pixels=pixels))
        per_frame = h * w // m2
        if kind == "image":
            ids += [VISION_START] + [IMAGE] * (t * per_frame) + [VISION_END]
        else:
            for f in range(t):
                ids += text(gen, 2)  # timestamp tokens, e.g. "<0.5 seconds>"
                ids += [VISION_START] + [VIDEO] * per_frame + [VISION_END]
    return dict(ids=ids, media=media)


def media_kwargs(media: list[dict]) -> dict[str, torch.Tensor]:
    images = [m for m in media if m["modality"] == "image"]
    videos = [m for m in media if m["modality"] == "video"]
    kw = {}
    if images:
        kw["pixel_values"] = torch.cat([m["pixels"] for m in images])
        kw["image_grid_thw"] = torch.tensor([m["grid"] for m in images])
    if videos:
        kw["pixel_values_videos"] = torch.cat([m["pixels"] for m in videos])
        kw["video_grid_thw"] = torch.tensor([m["grid"] for m in videos])
    return kw


def mm_types(cfg, ids: torch.Tensor) -> torch.Tensor:
    mm_type = torch.zeros_like(ids, dtype=torch.int32)
    mm_type[ids == cfg.image_token_id] = 1
    mm_type[ids == cfg.video_token_id] = 2
    return mm_type


@torch.no_grad()
def greedy(model, cfg, case: dict, n: int) -> list[int]:
    """`n` argmax tokens after the prompt (full forward per step, no cache)."""
    ids, kw = list(case["ids"]), media_kwargs(case["media"])
    for _ in range(n):
        t = torch.tensor([ids])
        logits = model(input_ids=t, mm_token_type_ids=mm_types(cfg, t), use_cache=False, **kw).logits
        ids.append(int(logits[0, -1].argmax()))
    return ids[len(case["ids"]) :]


@torch.no_grad()
def run_case(model, cfg, case: dict, decode_tokens: list[int]) -> tuple[dict[str, torch.Tensor], int]:
    prompt_len = len(case["ids"])
    ids = torch.tensor([case["ids"] + decode_tokens])
    mm_type = mm_types(cfg, ids)
    images = [m for m in case["media"] if m["modality"] == "image"]
    videos = [m for m in case["media"] if m["modality"] == "video"]
    kw = media_kwargs(case["media"])

    out: dict[str, torch.Tensor] = {"input_ids": ids[0].to(torch.int32)}
    # Media in order of appearance, each with its own encoder outputs.
    for i, m in enumerate(case["media"]):
        out[f"media.{i}.pixels"] = m["pixels"]
        grid = torch.tensor([m["grid"]])
        vis = model.model.get_image_features(m["pixels"], grid, return_dict=True)
        out[f"media.{i}.embeds"] = vis.pooler_output[0]
        for k, feat in enumerate(vis.deepstack_features):
            out[f"media.{i}.deepstack.{k}"] = feat[0]

    if images or videos:
        pos, delta = model.model.get_rope_index(
            ids, mm_token_type_ids=mm_type, image_grid_thw=kw.get("image_grid_thw"), video_grid_thw=kw.get("video_grid_thw")
        )
        out["position_ids"] = pos[:, 0].to(torch.int32)
        out["rope_delta"] = delta.reshape(1).to(torch.int32)
    else:
        out["position_ids"] = torch.arange(ids.shape[1], dtype=torch.int32).expand(3, -1).contiguous()
        out["rope_delta"] = torch.zeros(1, dtype=torch.int32)

    layer_out: list[torch.Tensor] = []
    hooks = [
        layer.register_forward_hook(lambda _m, _i, o: layer_out.append(o[0] if isinstance(o, tuple) else o))
        for layer in model.model.language_model.layers
    ]
    res = model(input_ids=ids, mm_token_type_ids=mm_type, use_cache=False, **kw)
    for h in hooks:
        h.remove()
    out["logits"] = res.logits[0].float()
    for i, h in enumerate(layer_out):
        out[f"decoder.{i}"] = h[0].float()  # layer output before DeepStack injection
    return out, prompt_len


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def gen_qwen3_vl(root: Path) -> None:
    out_dir = root / "tiny-qwen3-vl"
    out_dir.mkdir(parents=True, exist_ok=True)
    gen = torch.Generator().manual_seed(SEED)
    cfg = tiny_qwen3_vl_config()
    cfg._attn_implementation = "eager"
    model = Qwen3VLForConditionalGeneration(cfg).eval().float()
    reinit(model, gen)
    model.save_pretrained(out_dir, safe_serialization=True)

    specs = {
        "text": [17],
        "image": [5, ("image", (1, 8, 12)), 7],
        "two_images": [3, ("image", (1, 4, 4)), 4, ("image", (1, 6, 10)), 5],
        "video": [4, ("video", (2, 4, 6)), 6],
        "image_video": [2, ("image", (1, 4, 8)), 3, ("video", (2, 4, 4)), 4],
    }
    cases = []
    for name, parts in specs.items():
        case = build_case(gen, cfg, parts)
        decode = text(gen, 3)
        tensors, prompt_len = run_case(model, cfg, case, decode)
        path = out_dir / f"case_{name}.safetensors"
        safetensors.torch.save_file({k: v.contiguous() for k, v in tensors.items()}, path)
        cases.append(
            dict(
                name=name,
                file=path.name,
                prompt_len=prompt_len,
                total_len=prompt_len + len(decode),
                media=[dict(modality=m["modality"], grid=m["grid"]) for m in case["media"]],
            )
        )

    files = sorted(p for p in out_dir.iterdir() if p.name != "MANIFEST.json")
    manifest = dict(
        family="qwen3_vl",
        seed=SEED,
        generator=dict(
            script="tools/fixtures/gen_fixtures.py",
            transformers=transformers.__version__,
            torch=torch.__version__,
            numpy=np.__version__,
            python=platform.python_version(),
            attn_implementation="eager",
            dtype="float32",
        ),
        tokens=dict(vision_start=VISION_START, vision_end=VISION_END, image=IMAGE, video=VIDEO),
        cases=cases,
        sha256={p.name: sha256(p) for p in files},
    )
    (out_dir / "MANIFEST.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"wrote {out_dir} ({sum(p.stat().st_size for p in files) / 1e6:.2f} MB)")


@torch.no_grad()
def gen_real_qwen3_vl(checkpoint: Path, layers: int, out_dir: Path, attn: str = "eager") -> None:
    import real_cases

    cfg = transformers.AutoConfig.from_pretrained(checkpoint)
    cfg.text_config.num_hidden_layers = layers
    model = Qwen3VLForConditionalGeneration.from_pretrained(
        checkpoint, config=cfg, dtype=torch.float32, attn_implementation=attn
    ).eval()
    cfg_json = real_cases.truncated_config(checkpoint, layers)
    results = []
    for case in real_cases.build_cases(cfg_json) + real_cases.request_cases(cfg_json):
        media = [dict(m, pixels=torch.from_numpy(m["pixels"])) for m in case["media"]]
        torch_case = dict(ids=case["ids"], media=media)
        if "request" in case:
            case["decode"] = greedy(model, model.config, torch_case, real_cases.GREEDY_TOKENS)
        tensors, _ = run_case(model, model.config, torch_case, case["decode"])
        results.append((case, {k: v.contiguous().numpy() for k, v in tensors.items()}))
        print(f"  {case['name']}: {len(case['ids'])} + {len(case['decode'])} tokens")
    real_cases.write_fixture(
        out_dir,
        "qwen3_vl",
        cfg_json,
        checkpoint,
        dict(
            oracle="hf",
            script="tools/fixtures/gen_fixtures.py",
            transformers=transformers.__version__,
            torch=torch.__version__,
            attn_implementation=attn,
            dtype="float32",
            layers=layers,
        ),
        results,
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--checkpoint", type=Path, help="real checkpoint directory (HF format)")
    ap.add_argument("--layers", type=int, default=4, help="text layers kept with --checkpoint")
    # `sdpa` regenerates the same fixture with different f32 rounding: the
    # oracle's own noise floor, used to justify the real-checkpoint tolerances.
    ap.add_argument("--attn", choices=["eager", "sdpa"], default="eager")
    args = ap.parse_args()
    torch.use_deterministic_algorithms(True)
    if args.checkpoint:
        if args.out is None:
            raise SystemExit("--checkpoint needs --out (e.g. fixtures/hf/<name>)")
        gen_real_qwen3_vl(args.checkpoint, args.layers, args.out, args.attn)
    else:
        gen_qwen3_vl(args.out or Path("fixtures"))


if __name__ == "__main__":
    main()
