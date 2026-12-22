# /// script
# requires-python = ">=3.11"
# dependencies = [
#   "transformers==5.27.*",
#   "torch==2.16.*",
#   "torchvision==0.29.*",
#   "pillow==13.*",
#   "safetensors>=0.6",
#   "numpy>=2",
# ]
# ///
"""Generate processor golden fixtures (media preprocessing + chat templates).

The oracle is the HF processor stack of a real checkpoint: the torchvision
image/video processors (default when torchvision is installed), the PIL image
processor (what mlx-vlm runs), the jinja chat template and the tokenizer. Run
from the repo root:

    uv run tools/fixtures/gen_processor_fixtures.py \
        --checkpoint ~/.cache/huggingface/hub/models--Qwen--Qwen3-VL-4B-Instruct/snapshots/<rev> \
        --out fixtures/processor/qwen3-vl

Everything except the tokenizer is committed (inputs and expected frames are
lossless PNG, pixel_values are recorded as sha256 of their f32 LE bytes); the
tokenizer is resolved from the manifest's checkpoint at test time. Before
writing, the generator re-derives every pixel_values tensor from the recorded
resized frames with the documented normalize + patchify formulas and fails
unless they match HF bit for bit, so the recorded frames are a sufficient
specification of the resize step.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import shutil
from pathlib import Path

import numpy as np
import PIL
import safetensors.numpy
import torch
import torchvision
import transformers
from PIL import Image, ImageOps
from torchvision.transforms.v2 import InterpolationMode
from torchvision.transforms.v2 import functional as tvF
from transformers import AutoImageProcessor, AutoProcessor
from transformers.image_transforms import convert_to_rgb

from real_cases import checkpoint_info, sha256

SEED = 20270113
PROCESSOR_FILES = [
    "config.json",
    "chat_template.json",
    "preprocessor_config.json",
    "video_preprocessor_config.json",
    "tokenizer_config.json",
]

# Direct kernel cases: (name, (in_h, in_w), (out_h, out_w)); inputs are uniform
# noise, the worst case for fixed-point rounding.
RESIZE_CASES = [
    ("down2", (37, 53), (16, 24)),
    ("down7", (256, 192), (37, 27)),
    ("width_only", (64, 48), (64, 16)),
    ("height_only", (48, 64), (11, 64)),
    ("up3", (13, 17), (40, 50)),
    ("mixed", (30, 40), (45, 20)),
    ("extreme", (100, 90), (3, 5)),
    ("thin", (2, 50), (5, 7)),
    ("identity", (7, 9), (7, 9)),
]

# Image cases: synthetic content, written to `media/<name>.<ext>`.
IMAGE_CASES = [
    dict(name="a", hw=(220, 300)),
    dict(name="b", hw=(200, 512)),
    dict(name="gray", hw=(260, 260), mode="L"),
    dict(name="rgba", hw=(240, 280), mode="RGBA"),
    dict(name="jpeg", hw=(240, 320), fmt="jpeg"),
    dict(name="exif", hw=(150, 200), exif_orientation=6),
    dict(name="tiny", hw=(10, 20)),
    dict(name="wide", hw=(40, 1200)),
    dict(name="half", hw=(336, 272)),
    dict(name="maxpix", hw=(400, 600), kwargs=dict(size={"shortest_edge": 65536, "longest_edge": 131072})),
]
PIL_BACKEND_CASES = ["a", "tiny", "maxpix"]

# Video cases: `frames` source frames at `fps`; `sample` = HF fps-based sampling;
# `source` reuses another case's frames.
VIDEO_CASES = [
    dict(name="v6", frames=6, hw=(120, 160), fps=2.0),
    dict(name="v5", frames=5, hw=(64, 96), fps=1.0),
    dict(name="v30", frames=30, hw=(48, 64), fps=10.0, sample=True),
    dict(name="vcap", source="v6", frames=6, hw=(120, 160), fps=2.0, kwargs=dict(cap_pixels_per_frame=True, max_video_tokens=16)),
    dict(name="vsmall", frames=4, hw=(20, 40), fps=2.0),
]

WEATHER_TOOL = {
    "type": "function",
    "function": {
        "name": "get_weather",
        "description": "查询城市天气 (weather lookup) — supports \"quotes\", back\\slash, <html> & 'apostrophes'",
        "parameters": {
            "type": "object",
            "properties": {
                "city": {"type": "string", "description": "城市名, e.g. 北京"},
                "unit": {"type": "string", "enum": ["celsius", "fahrenheit"], "default": "celsius"},
                "days": {"type": "integer", "minimum": 1, "maximum": 14, "default": 3},
                "threshold": {"type": "number", "default": 0.5, "examples": [1e-05, 1e16, 100.0, -0.0, 1.5e-07, 123456789.125]},
                "detail": {"type": "boolean", "default": False, "nullable": None},
            },
            "required": ["city"],
        },
    },
}
CLICK_TOOL = {
    "type": "function",
    "function": {
        "name": "click",
        "description": "Click at a screen position.\nNewlines\tand tabs\u0001control.",
        "parameters": {
            "type": "object",
            "properties": {"x": {"type": "integer"}, "y": {"type": "integer"}},
            "required": ["x", "y"],
        },
    },
}

# Chat cases. `media` lists the media items in prompt order as "image:<case>"
# or "video:<case>" (cases above); the processor call samples video frames iff
# the referenced video case does.
CHAT_CASES = [
    dict(
        name="text_system",
        messages=[
            {"role": "system", "content": "You are a helpful assistant."},
            {"role": "user", "content": "Hello! 你好 🌞\n  indented line\n"},
        ],
        kwargs=dict(add_generation_prompt=True),
    ),
    dict(
        name="image",
        messages=[
            {
                "role": "user",
                "content": [{"type": "image"}, {"type": "text", "text": "Describe this image."}],
            }
        ],
        media=["image:a"],
        kwargs=dict(add_generation_prompt=True),
    ),
    dict(
        name="two_images_vision_id",
        messages=[
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "Compare "},
                    {"type": "image", "image": "b.png"},
                    {"type": "text", "text": " with "},
                    {"type": "image_url", "image_url": {"url": "gray.png"}},
                    {"type": "text", "text": "."},
                ],
            }
        ],
        media=["image:b", "image:gray"],
        kwargs=dict(add_generation_prompt=True, add_vision_id=True),
    ),
    dict(
        name="video",
        messages=[
            {
                "role": "user",
                "content": [{"type": "video"}, {"type": "text", "text": "What happens?"}],
            }
        ],
        media=["video:v6"],
        kwargs=dict(add_generation_prompt=True),
    ),
    dict(
        name="system_list_image_sampled_video",
        messages=[
            {"role": "system", "content": [{"type": "text", "text": "Be terse."}, {"type": "text", "text": " Use English."}]},
            {
                "role": "user",
                "content": [
                    {"type": "image"},
                    {"video": "clip.mp4"},
                    {"type": "text", "text": "Image vs video?"},
                ],
            },
        ],
        media=["image:tiny", "video:v30"],
        kwargs=dict(add_generation_prompt=True, add_vision_id=True),
    ),
    dict(
        name="tools",
        messages=[
            {"role": "system", "content": "You can call tools."},
            {"role": "user", "content": "北京和上海的天气？"},
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {
                        "type": "function",
                        "function": {
                            "name": "get_weather",
                            "arguments": {"city": "北京", "days": 2, "threshold": 0.1, "opts": {"raw": [1, 2.5, None, True], "note": "a\"b\\c\nd</tool_call>"}},
                        },
                    },
                    {"type": "function", "function": {"name": "get_weather", "arguments": '{"city": "上海"}'}},
                ],
            },
            {"role": "tool", "content": '{"temp": 3}'},
            {"role": "tool", "content": [{"type": "text", "text": '{"temp": 9}'}]},
            {"role": "assistant", "content": "Let me also click.", "tool_calls": [{"name": "click", "arguments": {"x": 10, "y": -20}}]},
            {"role": "tool", "content": "ok"},
            {"role": "assistant", "content": "北京 3°C，上海 9°C。"},
            {"role": "user", "content": "Thanks"},
        ],
        tools=[WEATHER_TOOL, CLICK_TOOL],
        kwargs=dict(add_generation_prompt=True),
    ),
    dict(
        name="tool_image",
        messages=[
            {"role": "user", "content": [{"type": "text", "text": "Take a screenshot."}]},
            {"role": "assistant", "content": "", "tool_calls": [{"function": {"name": "click", "arguments": {"x": 1, "y": 2}}}]},
            {"role": "tool", "content": [{"type": "image"}, {"type": "text", "text": "screenshot"}]},
        ],
        tools=[CLICK_TOOL],
        media=["image:rgba"],
        kwargs=dict(add_generation_prompt=True, add_vision_id=True),
    ),
    dict(
        name="multi_turn_no_gen",
        messages=[
            {"role": "user", "content": "1+1?"},
            {"role": "assistant", "content": [{"type": "text", "text": "2"}, {"type": "text", "text": "."}]},
            {"role": "user", "content": [{"type": "image"}, {"type": "text", "text": "And this?"}]},
            {"role": "assistant", "content": "A picture."},
        ],
        media=["image:half"],
        kwargs=dict(add_generation_prompt=False),
    ),
    dict(
        name="special_text",
        messages=[
            {
                "role": "user",
                "content": "{{ not a template }} {% raw %} <tool_call>x</tool_call> \\n \t tab\r\nCRLF  <|vision_end|>",
            },
        ],
        kwargs=dict(add_generation_prompt=True),
    ),
]


def synth(h: int, w: int, seed: int) -> np.ndarray:
    """Deterministic RGB content: smooth sinusoids (compressible), saturated
    rectangles (bicubic overshoot -> clamping) and a noise patch (rounding)."""
    rng = np.random.default_rng([SEED, seed])
    y, x = np.mgrid[0:h, 0:w].astype(np.float64)
    ph, fx, fy = rng.uniform(0, 2 * np.pi, 3), rng.uniform(1, 4, 3), rng.uniform(1, 4, 3)
    img = np.stack(
        [127.5 + 110 * np.sin(2 * np.pi * fx[c] * x / w + ph[c]) * np.cos(2 * np.pi * fy[c] * y / h + ph[c] / 2) for c in range(3)],
        -1,
    )
    for _ in range(4):
        y0, x0 = rng.integers(0, h), rng.integers(0, w)
        bh, bw = rng.integers(1, max(2, h // 3)), rng.integers(1, max(2, w // 3))
        img[y0 : y0 + bh, x0 : x0 + bw] = rng.choice([0.0, 255.0], 3)
    nh, nw = max(1, h // 6), max(1, w // 6)
    y0, x0 = rng.integers(0, h - nh + 1), rng.integers(0, w - nw + 1)
    img[y0 : y0 + nh, x0 : x0 + nw] = rng.integers(0, 256, (nh, nw, 3))
    return np.clip(np.rint(img), 0, 255).astype(np.uint8)


def tv_resize(frames: np.ndarray, hw: tuple[int, int]) -> np.ndarray:
    """(N, H, W, 3) u8 -> (N, h, w, 3) u8 via the exact torchvision call HF uses."""
    t = torch.from_numpy(np.ascontiguousarray(frames)).permute(0, 3, 1, 2).contiguous()
    out = tvF.resize(t, list(hw), interpolation=InterpolationMode.BICUBIC, antialias=True)
    return out.permute(0, 2, 3, 1).contiguous().numpy()


def pil_resize(frame: np.ndarray, hw: tuple[int, int]) -> np.ndarray:
    return np.asarray(Image.fromarray(frame).resize((hw[1], hw[0]), resample=Image.Resampling.BICUBIC))


def normalize_torch(u8: np.ndarray) -> np.ndarray:
    """Torchvision backend: rescale and normalize fused into (x - 127.5) / 127.5."""
    c = np.float32(127.5)
    return (u8.astype(np.float32) - c) / c


def normalize_pil(u8: np.ndarray) -> np.ndarray:
    """PIL backend: f64 rescale by 1/255, cast to f32, then (x - 0.5) / 0.5."""
    x = (u8.astype(np.float64) * (1 / 255)).astype(np.float32)
    return (x - np.float32(0.5)) / np.float32(0.5)


def patchify(frames: np.ndarray, patch: int, temporal: int, merge: int) -> tuple[np.ndarray, list[int]]:
    """(T, H, W, C) f32 -> (gt*gh*gw, C*temporal*patch*patch); pads T by
    repeating the last frame (a single image is repeated `temporal` times)."""
    t, h, w, c = frames.shape
    if t % temporal:
        frames = np.concatenate([frames, np.repeat(frames[-1:], temporal - t % temporal, 0)])
    t = frames.shape[0]
    gt, gh, gw = t // temporal, h // patch, w // patch
    x = frames.transpose(0, 3, 1, 2).reshape(gt, temporal, c, gh // merge, merge, patch, gw // merge, merge, patch)
    x = x.transpose(0, 3, 6, 4, 7, 2, 1, 5, 8)
    return np.ascontiguousarray(x.reshape(gt * gh * gw, c * temporal * patch * patch)), [gt, gh, gw]


def f32_sha256(x: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(x, dtype="<f4").tobytes()).hexdigest()


def strip(frames: np.ndarray) -> np.ndarray:
    """(N, h, w, 3) -> (N*h, w, 3) for single-PNG storage."""
    return frames.reshape(-1, *frames.shape[2:])


def save_png(path: Path, arr: np.ndarray) -> None:
    Image.fromarray(arr).save(path, optimize=True)


def make_image_input(case: dict, media_dir: Path, seed: int) -> Path:
    h, w = case["hw"]
    rgb = synth(h, w, seed)
    mode = case.get("mode", "RGB")
    if mode == "L":
        img = Image.fromarray(rgb[..., 1])
    elif mode == "RGBA":
        alpha = np.clip(np.rint(np.linspace(0, 255, w))[None, :] + np.zeros((h, 1)), 0, 255).astype(np.uint8)
        alpha[: h // 4] = 255
        alpha[h // 4 : h // 2] = 0
        img = Image.fromarray(np.concatenate([rgb, alpha[..., None]], -1), "RGBA")
    else:
        img = Image.fromarray(rgb)
    if case.get("fmt") == "jpeg":
        path = media_dir / f"{case['name']}.jpg"
        img.save(path, quality=90)
    else:
        path = media_dir / f"{case['name']}.png"
        if (o := case.get("exif_orientation")) is not None:
            exif = Image.Exif()
            exif[0x0112] = o
            img.save(path, exif=exif, optimize=True)
        else:
            img.save(path, optimize=True)
    return path


def check_equal(name: str, ours: np.ndarray, theirs: np.ndarray) -> None:
    if ours.shape != theirs.shape or ours.tobytes() != theirs.tobytes():
        raise SystemExit(f"{name}: reconstructed pixel_values differ from HF (shape {ours.shape} vs {theirs.shape})")


def gen_resize(out: Path) -> list[dict]:
    rng = np.random.default_rng([SEED, 1])
    tensors, cases = {}, []
    for name, (ih, iw), (oh, ow) in RESIZE_CASES:
        x = rng.integers(0, 256, (ih, iw, 3), dtype=np.uint8)
        tensors[f"{name}.in"] = x
        tensors[f"{name}.torch"] = tv_resize(x[None], (oh, ow))[0]
        tensors[f"{name}.pillow"] = pil_resize(x, (oh, ow))
        cases.append(dict(name=name, input=[ih, iw], output=[oh, ow]))
    safetensors.numpy.save_file({k: np.ascontiguousarray(v) for k, v in tensors.items()}, out / "resize.safetensors")
    return cases


def gen_images(ckpt: Path, out: Path, processor) -> tuple[list[dict], dict]:
    media_dir = out / "media"
    ip_tv = processor.image_processor
    ip_pil = AutoImageProcessor.from_pretrained(ckpt, backend="pil")
    assert type(ip_pil).__name__.endswith("Pil"), type(ip_pil).__name__
    cfg = ip_tv
    patch, temporal, merge = cfg.patch_size, cfg.temporal_patch_size, cfg.merge_size
    cases, loaded = [], {}
    for i, case in enumerate(IMAGE_CASES):
        path = make_image_input(case, media_dir, 100 + i)
        # What HF sees for a path/URL (load_image) is exif_transpose + convert;
        # we hand the processor the transposed image in its original mode so
        # its own convert_to_rgb (alpha composite onto white) is exercised.
        img = ImageOps.exif_transpose(Image.open(path))
        img.load()
        rgb = np.asarray(convert_to_rgb(img))
        rgb_name = path.name
        if path.suffix != ".png" or img.mode != "RGB" or not np.array_equal(np.asarray(Image.open(path)), rgb):
            rgb_name = f"{case['name']}.rgb.png"
            save_png(media_dir / rgb_name, rgb)
        loaded[case["name"]] = img
        kwargs = case.get("kwargs", {})
        backends = ["torchvision"] + (["pil"] if case["name"] in PIL_BACKEND_CASES else [])
        for backend in backends:
            ip = ip_tv if backend == "torchvision" else ip_pil
            res = ip(images=[img], return_tensors="np", **kwargs)
            pv, grid = res["pixel_values"], [int(g) for g in res["image_grid_thw"][0]]
            hw = (grid[1] * patch, grid[2] * patch)
            if backend == "torchvision":
                resized = tv_resize(rgb[None], hw)[0]
                ours, our_grid = patchify(normalize_torch(resized)[None], patch, temporal, merge)
            else:
                resized = pil_resize(rgb, hw)
                ours, our_grid = patchify(normalize_pil(resized)[None], patch, temporal, merge)
            check_equal(f"image {case['name']} ({backend})", ours, pv)
            assert our_grid == grid, (our_grid, grid)
            suffix = "" if backend == "torchvision" else ".pil"
            save_png(media_dir / f"{case['name']}.resized{suffix}.png", resized)
            cases.append(
                dict(
                    name=case["name"],
                    backend=backend,
                    input=path.name,
                    rgb=rgb_name,
                    resized=f"{case['name']}.resized{suffix}.png",
                    input_hw=list(case["hw"]),
                    resized_hw=list(hw),
                    grid=grid,
                    kwargs=kwargs,
                    pixel_values_shape=list(pv.shape),
                    pixel_values_sha256=f32_sha256(pv),
                )
            )
            print(f"image {case['name']:7s} {backend:11s} {case['hw']} -> {hw} grid {grid}")
    return cases, loaded


def gen_videos(out: Path, processor) -> tuple[list[dict], dict]:
    media_dir = out / "media"
    vp = processor.video_processor
    patch, temporal, merge = vp.patch_size, vp.temporal_patch_size, vp.merge_size
    cases, loaded, sources = [], {}, {}
    for i, case in enumerate(VIDEO_CASES):
        h, w = case["hw"]
        if (src := case.get("source")) is not None:
            frames, frames_name = sources[src]
            assert frames.shape[:3] == (case["frames"], h, w)
        else:
            frames = np.stack([synth(h, w, 1000 + 100 * i + f) for f in range(case["frames"])])
            frames_name = f"{case['name']}.frames.png"
            save_png(media_dir / frames_name, strip(frames))
        sources[case["name"]] = (frames, frames_name)
        sample = case.get("sample", False)
        metadata = dict(total_num_frames=len(frames), fps=case["fps"])
        if not sample:
            metadata["frames_indices"] = list(range(len(frames)))
        kwargs = case.get("kwargs", {})
        res = vp(videos=[frames], video_metadata=[metadata], do_sample_frames=sample, return_metadata=True, return_tensors="np", **kwargs)
        pv, grid = res["pixel_values_videos"], [int(g) for g in res["video_grid_thw"][0]]
        meta = res["video_metadata"][0]
        indices = [int(j) for j in meta.frames_indices]
        hw = (grid[1] * patch, grid[2] * patch)
        resized = tv_resize(frames[indices], hw)
        ours, our_grid = patchify(normalize_torch(resized), patch, temporal, merge)
        check_equal(f"video {case['name']}", ours, pv)
        assert our_grid == grid, (our_grid, grid)
        save_png(media_dir / f"{case['name']}.resized.png", strip(resized))
        # `replace_video_token` groups by temporal_patch_size; `_calculate_timestamps`
        # pads its argument in place: pass a copy.
        timestamps = [float(t) for t in processor._calculate_timestamps(list(indices), meta.fps, temporal)]
        loaded[case["name"]] = (frames, metadata, sample)
        cases.append(
            dict(
                name=case["name"],
                frames=frames_name,
                resized=f"{case['name']}.resized.png",
                num_frames=len(frames),
                frame_hw=[h, w],
                fps=case["fps"],
                sample=sample,
                indices=indices,
                resized_hw=list(hw),
                grid=grid,
                timestamps=timestamps,
                kwargs=kwargs,
                pixel_values_shape=list(pv.shape),
                pixel_values_sha256=f32_sha256(pv),
            )
        )
        print(f"video {case['name']:7s} {len(frames)}x{case['hw']} @ {case['fps']} -> idx {indices} {hw} grid {grid} ts {timestamps}")
    return cases, loaded


def gen_chats(processor, images: dict, videos: dict) -> list[dict]:
    tok = processor.tokenizer
    cases = []
    for case in CHAT_CASES:
        kwargs = case.get("kwargs", {})
        tools = case.get("tools")
        rendered = processor.apply_chat_template(case["messages"], tools=tools, tokenize=False, **kwargs)
        imgs, vids, metas, sample = [], [], [], None
        for ref in case.get("media", []):
            kind, name = ref.split(":")
            if kind == "image":
                imgs.append(images[name])
            else:
                frames, metadata, s = videos[name]
                assert sample in (None, s), "one sampling mode per chat case"
                sample = s
                vids.append(frames)
                metas.append({k: list(v) if isinstance(v, list) else v for k, v in metadata.items()})
        call = dict(text=[rendered], return_tensors="np")
        if imgs:
            call["images"] = imgs
        if vids:
            call.update(videos=vids, video_metadata=metas, do_sample_frames=sample)
        ids = [int(t) for t in processor(**call)["input_ids"][0]]
        expanded = tok.decode(ids, skip_special_tokens=False)
        assert tok(expanded, add_special_tokens=False)["input_ids"] == ids, f"{case['name']}: expanded text does not re-tokenize"
        cases.append(
            dict(
                name=case["name"],
                messages=case["messages"],
                tools=tools,
                kwargs=kwargs,
                media=case.get("media", []),
                rendered=rendered,
                expanded=expanded,
                input_ids=ids,
            )
        )
        print(f"chat  {case['name']:32s} rendered {len(rendered):5d} chars, {len(ids):5d} ids")
    return cases


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--checkpoint", type=Path, required=True, help="HF snapshot dir with processor + tokenizer files")
    ap.add_argument("--out", type=Path, default=Path("fixtures/processor/qwen3-vl"))
    args = ap.parse_args()
    ckpt, out = args.checkpoint.expanduser(), args.out
    if out.exists():
        shutil.rmtree(out)
    (out / "media").mkdir(parents=True)
    (out / "processor").mkdir()
    for f in PROCESSOR_FILES:
        shutil.copy(ckpt / f, out / "processor" / f)

    processor = AutoProcessor.from_pretrained(ckpt)
    assert type(processor.image_processor).__name__ == "Qwen2VLImageProcessor", type(processor.image_processor).__name__
    resize = gen_resize(out)
    image_cases, images = gen_images(ckpt, out, processor)
    video_cases, videos = gen_videos(out, processor)
    chat_cases = gen_chats(processor, images, videos)
    cases = dict(resize=resize, images=image_cases, videos=video_cases, chats=chat_cases)
    (out / "cases.json").write_text(json.dumps(cases, indent=1, ensure_ascii=False) + "\n")

    files = sorted(p for p in out.rglob("*") if p.is_file() and p.name != "MANIFEST.json")
    manifest = dict(
        family="qwen3_vl",
        seed=SEED,
        checkpoint=checkpoint_info(ckpt),
        generator=dict(
            python=platform.python_version(),
            numpy=np.__version__,
            torch=torch.__version__,
            torchvision=torchvision.__version__,
            pillow=PIL.__version__,
            transformers=transformers.__version__,
            torch_cpu_capability=torch.backends.cpu.get_cpu_capability(),
        ),
        sha256={str(p.relative_to(out)): sha256(p) for p in files},
    )
    (out / "MANIFEST.json").write_text(json.dumps(manifest, indent=2) + "\n")
    size = sum(p.stat().st_size for p in files) / 1e6
    print(f"wrote {out} ({size:.2f} MB, {len(files)} files)")


if __name__ == "__main__":
    main()
