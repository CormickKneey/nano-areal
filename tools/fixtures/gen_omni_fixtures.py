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
"""Generate Qwen2.5-Omni thinker golden fixtures (model + processor).

Three modes, run from the repo root:

* tiny model (default): a random tiny `Qwen2_5OmniThinkerForConditionalGeneration`
  (window + full attention vision blocks, chunked audio encoder, Qwen2 LM
  with M-RoPE) and cases covering text, image, audio, video and video with
  its soundtrack (`use_audio_in_video`, TMRoPE chunk interleave). Same format
  as `gen_fixtures.py` (audio "pixels" are the log-mel `[mel, frames]`,
  grid `[frames, 1, 1]`):

      uv run tools/fixtures/gen_omni_fixtures.py [--out fixtures]

* processor: HF `Qwen2_5OmniProcessor` of a real checkpoint on synthetic
  images, videos, WAV files and chats; same format as
  `gen_processor_fixtures.py` plus `audios` cases whose Whisper log-mel
  features are stored in `audio.safetensors`:

      uv run tools/fixtures/gen_omni_fixtures.py --processor \
          --checkpoint ~/.cache/huggingface/hub/models--Qwen--Qwen2.5-Omni-3B/snapshots/<rev> \
          --out fixtures/processor/qwen2.5-omni

* real checkpoint: f32 HF eager thinker, text tower truncated to `--layers`,
  full vision and audio towers; synthetic cases plus processor-fixture chats
  continued greedily (run the processor mode first):

      uv run tools/fixtures/gen_omni_fixtures.py \
          --checkpoint ~/.cache/huggingface/hub/models--Qwen--Qwen2.5-Omni-3B/snapshots/<rev> \
          --layers 4 --out fixtures/hf/qwen2.5-omni-3b-l4
"""

from __future__ import annotations

import argparse
import json
import math
import platform
import shutil
import struct
from pathlib import Path

import numpy as np
import PIL
import safetensors.numpy
import safetensors.torch
import torch
import torchvision
import transformers
from PIL import Image, ImageOps
from transformers import (
    AutoConfig,
    AutoImageProcessor,
    AutoProcessor,
    Qwen2_5OmniProcessor,
    Qwen2_5OmniThinkerConfig,
    Qwen2_5OmniThinkerForConditionalGeneration,
)
from transformers.image_transforms import convert_to_rgb

import real_cases
from gen_processor_fixtures import make_image_input, check_equal, save_png, strip, synth, tv_resize, pil_resize
from real_cases import checkpoint_info, f32_sha256, patchify, sha256

SEED = 20270301
TEXT_VOCAB = 400  # tiny model: ordinary text ids are drawn from [0, TEXT_VOCAB)
VISION_START, VISION_END, IMAGE, VIDEO, AUDIO, AUDIO_START, AUDIO_END = 498, 499, 500, 501, 502, 503, 504
# `Qwen2_5OmniProcessor` hard-codes fps 2 for `video_second_per_grid` (= temporal_patch_size / fps).
VIDEO_FPS = 2.0

# Parts: text run length, ("image" | "video", (t, h, w)), ("audio", frames) or
# ("video_audio", (t, h, w), frames): a video with its soundtrack.
TINY_SPECS: dict[str, list] = {
    "text": [17],
    "image": [5, ("image", (1, 8, 12)), 7],
    "audio": [4, ("audio", 75), 5],
    "video": [4, ("video", (3, 4, 6)), 6],
    # Video chunks (2 s = 2 temporal steps) V8 A50 V8 A7 V4.
    "video_audio": [3, ("video_audio", (5, 4, 4), 230), 4],
    # V8 A50 V8 A7: the closing tokens restart after the last (audio) chunk,
    # below the video's highest position (HF `get_rope_index` behaviour).
    "video_audio_short": [2, ("video_audio", (4, 4, 4), 230), 3],
    # V8 A50 A27: audio outlasts the video.
    "video_audio_tail": [2, ("video_audio", (2, 4, 4), 310), 3],
    "image_audio": [2, ("audio", 40), 2, ("image", (1, 6, 10)), 3, ("audio", 21), 4],
}
REAL_SPECS: dict[str, list] = {
    "text": [17],
    "image": [5, ("image", (1, 8, 12)), 7],
    "audio": [4, ("audio", 150), 5],
    "video": [4, ("video", (2, 4, 6)), 6],
    "video_audio": [3, ("video_audio", (3, 4, 4), 230), 4],
}
DECODE_TOKENS = 3


def tiny_config() -> Qwen2_5OmniThinkerConfig:
    return Qwen2_5OmniThinkerConfig(
        text_config=dict(
            vocab_size=512,
            hidden_size=96,
            intermediate_size=192,
            num_hidden_layers=3,
            num_attention_heads=4,
            num_key_value_heads=2,
            hidden_act="silu",
            rms_norm_eps=1e-6,
            max_position_embeddings=4096,
            rope_parameters=dict(rope_type="default", rope_theta=1_000_000.0, mrope_section=[2, 5, 5]),
            tie_word_embeddings=False,
        ),
        vision_config=dict(
            depth=4,
            hidden_size=64,
            intermediate_size=128,
            num_heads=4,
            patch_size=8,
            spatial_merge_size=2,
            temporal_patch_size=2,
            window_size=32,  # 2 x 2 merged units per window
            fullatt_block_indexes=[2],
            out_hidden_size=96,
            in_channels=3,
        ),
        audio_config=dict(
            num_mel_bins=128,
            encoder_layers=2,
            encoder_attention_heads=4,
            encoder_ffn_dim=64,
            d_model=32,
            max_source_positions=1500,
            n_window=8,  # 16-frame attention chunks
            output_dim=96,
        ),
        audio_token_index=AUDIO,
        image_token_index=IMAGE,
        video_token_index=VIDEO,
        audio_start_token_id=AUDIO_START,
        audio_end_token_id=AUDIO_END,
        vision_start_token_id=VISION_START,
        vision_end_token_id=VISION_END,
        position_id_per_seconds=25,
        seconds_per_chunk=2,
        tie_word_embeddings=False,
    )


@torch.no_grad()
def reinit(model: torch.nn.Module, gen: torch.Generator) -> None:
    """Larger-than-default random weights so every path moves the logits."""
    for name, p in model.named_parameters():
        shape = p.shape
        if name.endswith("embed_tokens.weight"):
            v = torch.randn(shape, generator=gen) * 0.3
        elif name.endswith("weight") and p.ndim == 1:  # RMSNorm / LayerNorm scales
            v = 1.0 + 0.1 * torch.randn(shape, generator=gen)
        elif name.endswith("bias"):
            v = 0.1 * torch.randn(shape, generator=gen)
        else:
            v = torch.randn(shape, generator=gen) / math.sqrt(math.prod(shape[1:]))
        p.copy_(v)


def audio_tokens(frames: int) -> int:
    """HF `_get_feat_extract_output_lengths`: conv stride 2, then avg-pool 2."""
    return ((frames - 1) // 2 + 1 - 2) // 2 + 1


def interleave(grid: list[int], merge: int, n_audio: int, temporal: int, tokens: dict) -> list[int]:
    """`Qwen2_5OmniProcessor.replace_video_with_audio_token` (as ids)."""
    t, h, w = grid
    spg = temporal / VIDEO_FPS
    video_pos = np.repeat(np.arange(t), (h // merge) * (w // merge)) * spg * 25
    per_chunk = int(25 * 2)
    vchunks = Qwen2_5OmniProcessor.get_chunked_index(None, video_pos, per_chunk)
    achunks = Qwen2_5OmniProcessor.get_chunked_index(None, np.arange(n_audio), per_chunk)
    ids = [tokens["audio_start"]]
    for j in range(max(len(vchunks), len(achunks))):
        if j < len(vchunks):
            ids += [tokens["video"]] * (vchunks[j][1] - vchunks[j][0])
        if j < len(achunks):
            ids += [tokens["audio"]] * (achunks[j][1] - achunks[j][0])
    return ids + [tokens["audio_end"]]


def build_case(parts: list, vc: dict, tokens: dict, text, pixels, mel) -> dict:
    """`text(n)` ids, `pixels(rows, dim)` patches and `mel(frames)` features
    come from the caller's generator (torch for tiny, numpy for real)."""
    merge = vc["spatial_merge_size"]
    patch_dim = vc["in_channels"] * vc["temporal_patch_size"] * vc["patch_size"] ** 2
    ids: list[int] = []
    media = []
    use_audio_in_video = False
    for part in parts:
        if isinstance(part, int):
            ids += text(part)
            continue
        kind = part[0]
        if kind == "audio":
            frames = part[1]
            media.append(dict(modality="audio", grid=[frames, 1, 1], pixels=mel(frames)))
            ids += [tokens["audio_start"]] + [tokens["audio"]] * audio_tokens(frames) + [tokens["audio_end"]]
            continue
        t, h, w = part[1]
        modality = "image" if kind == "image" else "video"
        media.append(dict(modality=modality, grid=[t, h, w], pixels=pixels(t * h * w, patch_dim)))
        n = t * h * w // merge**2
        if kind == "video_audio":
            use_audio_in_video = True
            frames = part[2]
            media.append(dict(modality="audio", grid=[frames, 1, 1], pixels=mel(frames)))
            run = interleave([t, h, w], merge, audio_tokens(frames), vc["temporal_patch_size"], tokens)
            ids += [tokens["vision_start"]] + run + [tokens["vision_end"]]
        else:
            ids += [tokens["vision_start"]] + [tokens[modality]] * n + [tokens["vision_end"]]
    return dict(ids=ids, media=media, use_audio_in_video=use_audio_in_video)


def as_torch(x) -> torch.Tensor:
    return x if isinstance(x, torch.Tensor) else torch.from_numpy(np.ascontiguousarray(x))


def media_kwargs(media: list[dict], temporal: int) -> dict[str, torch.Tensor]:
    images = [m for m in media if m["modality"] == "image"]
    videos = [m for m in media if m["modality"] == "video"]
    audios = [m for m in media if m["modality"] == "audio"]
    kw = {}
    if images:
        kw["pixel_values"] = torch.cat([as_torch(m["pixels"]) for m in images])
        kw["image_grid_thw"] = torch.tensor([m["grid"] for m in images])
    if videos:
        kw["pixel_values_videos"] = torch.cat([as_torch(m["pixels"]) for m in videos])
        kw["video_grid_thw"] = torch.tensor([m["grid"] for m in videos])
        kw["video_second_per_grid"] = torch.tensor([temporal / VIDEO_FPS] * len(videos))
    if audios:
        longest = max(m["grid"][0] for m in audios)
        feats = torch.zeros(len(audios), audios[0]["pixels"].shape[0], longest)
        mask = torch.zeros(len(audios), longest, dtype=torch.long)
        for k, m in enumerate(audios):
            n = m["grid"][0]
            feats[k, :, :n] = as_torch(m["pixels"])
            mask[k, :n] = 1
        kw["input_features"] = feats
        kw["feature_attention_mask"] = mask
    return kw


def positions(model, ids: torch.Tensor, kw: dict, use_audio_in_video: bool) -> tuple[torch.Tensor, torch.Tensor]:
    """HF `get_rope_index` -> ((3, L), rope_delta)."""
    mask = torch.ones_like(ids)
    seqlens = kw["feature_attention_mask"].sum(-1) if "feature_attention_mask" in kw else None
    pos, delta = model.model.get_rope_index(
        ids,
        kw.get("image_grid_thw"),
        kw.get("video_grid_thw"),
        mask,
        use_audio_in_video,
        seqlens,
        kw.get("video_second_per_grid"),
    )
    return pos[:, 0], delta.reshape(1)


def encode(model, m: dict) -> torch.Tensor:
    pixels = as_torch(m["pixels"])
    if m["modality"] == "audio":
        mask = torch.ones(1, pixels.shape[1], dtype=torch.long)
        return model.model.get_audio_features(pixels[None], mask, return_dict=True).last_hidden_state
    grid = torch.tensor([m["grid"]])
    get = model.model.get_image_features if m["modality"] == "image" else model.model.get_video_features
    return get(pixels, grid, return_dict=True).pooler_output[0]


@torch.no_grad()
def forward(model, case: dict, ids: list[int], temporal: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    t = torch.tensor([ids])
    kw = media_kwargs(case["media"], temporal)
    pos, delta = positions(model, t, kw, case["use_audio_in_video"])
    logits = model(
        input_ids=t, position_ids=pos[:, None], attention_mask=torch.ones_like(t), use_cache=False, **kw
    ).logits[0]
    return logits.float(), pos, delta


@torch.no_grad()
def greedy(model, case: dict, n: int, temporal: int) -> list[int]:
    """`n` argmax tokens after the prompt (full forward per step, no cache)."""
    ids = list(case["ids"])
    for _ in range(n):
        logits, _, _ = forward(model, case, ids, temporal)
        ids.append(int(logits[-1].argmax()))
    return ids[len(case["ids"]) :]


@torch.no_grad()
def run_case(model, case: dict, decode: list[int], temporal: int) -> dict[str, torch.Tensor]:
    ids = case["ids"] + decode
    out: dict[str, torch.Tensor] = {"input_ids": torch.tensor(ids, dtype=torch.int32)}
    for i, m in enumerate(case["media"]):
        out[f"media.{i}.pixels"] = as_torch(m["pixels"]).float()
        out[f"media.{i}.embeds"] = encode(model, m).float()
    logits, pos, delta = forward(model, case, ids, temporal)
    out["position_ids"] = pos.to(torch.int32).contiguous()
    out["rope_delta"] = delta.to(torch.int32)
    out["logits"] = logits
    return out


def tokens_of(cfg) -> dict:
    """Placeholder ids of a thinker config (object or dict)."""
    get = (lambda k: cfg[k]) if isinstance(cfg, dict) else (lambda k: getattr(cfg, k))
    return dict(
        vision_start=get("vision_start_token_id"),
        vision_end=get("vision_end_token_id"),
        image=get("image_token_index"),
        video=get("video_token_index"),
        audio=get("audio_token_index"),
        audio_start=get("audio_start_token_id"),
        audio_end=get("audio_end_token_id"),
    )


def gen_tiny(root: Path) -> None:
    out_dir = root / "tiny-qwen2.5-omni"
    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True)
    gen = torch.Generator().manual_seed(SEED)
    cfg = tiny_config()
    cfg._attn_implementation = "eager"
    model = Qwen2_5OmniThinkerForConditionalGeneration(cfg).eval().float()
    reinit(model, gen)
    model.save_pretrained(out_dir, safe_serialization=True)

    vc = cfg.vision_config.to_dict()
    tok = tokens_of(cfg)
    text = lambda n: torch.randint(0, TEXT_VOCAB, (n,), generator=gen).tolist()  # noqa: E731
    pixels = lambda rows, dim: torch.randn((rows, dim), generator=gen)  # noqa: E731
    mel = lambda frames: torch.randn((cfg.audio_config.num_mel_bins, frames), generator=gen)  # noqa: E731
    cases = []
    for name, parts in TINY_SPECS.items():
        case = build_case(parts, vc, tok, text, pixels, mel)
        decode = text(DECODE_TOKENS)
        tensors = run_case(model, case, decode, vc["temporal_patch_size"])
        path = out_dir / f"case_{name}.safetensors"
        safetensors.torch.save_file({k: v.contiguous() for k, v in tensors.items()}, path)
        cases.append(
            dict(
                name=name,
                file=path.name,
                prompt_len=len(case["ids"]),
                total_len=len(case["ids"]) + len(decode),
                media=[dict(modality=m["modality"], grid=m["grid"]) for m in case["media"]],
            )
        )
        print(f"  {name}: {len(case['ids'])} + {len(decode)} tokens, media {[m['grid'] for m in case['media']]}")

    files = sorted(p for p in out_dir.iterdir() if p.name != "MANIFEST.json")
    manifest = dict(
        family="qwen2_5_omni",
        seed=SEED,
        generator=dict(
            script="tools/fixtures/gen_omni_fixtures.py",
            transformers=transformers.__version__,
            torch=torch.__version__,
            numpy=np.__version__,
            python=platform.python_version(),
            attn_implementation="eager",
            dtype="float32",
        ),
        tokens=tok,
        cases=cases,
        sha256={p.name: sha256(p) for p in files},
    )
    (out_dir / "MANIFEST.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"wrote {out_dir} ({sum(p.stat().st_size for p in files) / 1e6:.2f} MB)")


# ---------------------------------------------------------------- processor

PROCESSOR_FILES = ["config.json", "chat_template.json", "preprocessor_config.json", "tokenizer_config.json"]
IMAGE_CASES = [
    dict(name="a", hw=(220, 300)),
    dict(name="gray", hw=(130, 130), mode="L"),
    dict(name="rgba", hw=(120, 140), mode="RGBA"),
    dict(name="exif", hw=(75, 100), exif_orientation=6),
    dict(name="tiny", hw=(10, 20)),
]
PIL_BACKEND_CASES = ["a"]
# archon samples a video to 2 fps iff its source rate is higher (HF: the
# processor's `do_sample_frames` with `fps=2`, else every frame is kept).
VIDEO_CASES = [
    dict(name="v6", frames=6, hw=(120, 160), fps=2.0),
    dict(name="v5", frames=5, hw=(64, 160), fps=1.0),
    dict(name="v30", frames=30, hw=(60, 40), fps=10.0),
]
# WAV inputs: `format` (PCM bits or "f32"), `channels`, duration in samples
# at 16 kHz; `kwargs` go to the feature extractor.
AUDIO_CASES = [
    dict(name="short", samples=7200, format=16),  # 0.45 s, a multiple of the hop
    dict(name="odd", samples=19753, format=16),  # 1.23 s, not a multiple of the hop
    dict(name="stereo", samples=24000, format="f32", channels=2),
    dict(name="pcm24", samples=12345, format=24, extensible=True),
    dict(name="silence", samples=4000, format=16, silent=True),
    dict(name="trunc", samples=24000, format=16, kwargs=dict(max_length=16000)),
    dict(name="long", samples=192000, format=16),  # 12 s: many encoder chunks
]
CHAT_CASES = [
    dict(
        name="text_system",
        messages=[
            {"role": "system", "content": "You are Qwen, a virtual human."},
            {"role": "user", "content": "Hello! 你好 🌞\n  indented line\n"},
        ],
        kwargs=dict(add_generation_prompt=True),
    ),
    dict(
        name="image",
        messages=[{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": "Describe this image."}]}],
        media=["image:a"],
        kwargs=dict(add_generation_prompt=True),
    ),
    dict(
        name="audio",
        messages=[{"role": "user", "content": [{"type": "audio"}, {"type": "text", "text": "What do you hear?"}]}],
        media=["audio:odd"],
        kwargs=dict(add_generation_prompt=True),
    ),
    dict(
        name="video",
        messages=[{"role": "user", "content": [{"type": "video"}, {"type": "text", "text": "What happens?"}]}],
        media=["video:v6"],
        kwargs=dict(add_generation_prompt=True),
    ),
    dict(
        name="video_audio",
        messages=[{"role": "user", "content": [{"type": "video"}, {"type": "text", "text": "Describe the clip."}]}],
        media=["video:v6+audio:long"],
        kwargs=dict(add_generation_prompt=True),
    ),
    dict(
        name="mixed_ids",
        messages=[
            {"role": "system", "content": [{"type": "text", "text": "Be terse."}]},
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": "tiny.png"},
                    {"type": "audio", "audio": "a.wav"},
                    {"type": "text", "text": "and"},
                    {"type": "video", "video": "clip.mp4"},
                    {"type": "audio_url", "audio_url": "b.wav"},
                ],
            },
        ],
        media=["image:tiny", "audio:short", "video:v30+audio:odd", "audio:pcm24"],
        kwargs=dict(add_generation_prompt=True, add_vision_id=True, add_audio_id=True),
    ),
    dict(
        name="multi_turn_no_gen",
        messages=[
            {"role": "user", "content": "1+1?"},
            {"role": "assistant", "content": [{"type": "text", "text": "2"}, {"type": "text", "text": "."}]},
            {"role": "user", "content": [{"type": "audio"}, {"type": "text", "text": "And this?"}]},
            {"role": "assistant", "content": "Silence."},
        ],
        media=["audio:silence"],
        kwargs=dict(add_generation_prompt=False),
    ),
]


def synth_audio(n: int, seed: int, rate: int = 16000, channels: int = 1) -> np.ndarray:
    """Deterministic (n, channels) f64 in [-1, 1): a log sine sweep, a tone,
    a short burst and white noise."""
    rng = np.random.default_rng([SEED, seed])
    t = np.arange(n) / rate
    out = []
    for c in range(channels):
        f0, f1 = rng.uniform(80, 400), rng.uniform(2000, 7500)
        dur = max(t[-1], 1e-3)
        sweep = np.sin(2 * np.pi * f0 * dur / np.log(f1 / f0) * (np.exp(t / dur * np.log(f1 / f0)) - 1))
        tone = 0.3 * np.sin(2 * np.pi * rng.uniform(200, 1000) * t + rng.uniform(0, 2 * np.pi))
        burst = np.zeros(n)
        a = int(rng.integers(0, max(1, n - n // 8)))
        burst[a : a + n // 8] = rng.uniform(-0.8, 0.8, len(burst[a : a + n // 8]))
        x = 0.4 * sweep + tone + burst + 0.05 * rng.standard_normal(n)
        out.append(np.clip(x * 0.6, -1.0, 0.999))
    return np.stack(out, -1)


def write_wav(path: Path, x: np.ndarray, fmt, rate: int = 16000, extensible: bool = False) -> np.ndarray:
    """Write (n, channels) samples; returns the stored values decoded to
    mono f32 exactly as `archon_media::decode_wav` does."""
    channels = x.shape[1]
    if fmt == "f32":
        stored = x.astype("<f4")
        data, tag, bits, decoded = stored.tobytes(), 3, 32, stored.astype(np.float64)
    else:
        bits = fmt
        scale = 2 ** (bits - 1)
        q = np.clip(np.rint(x * scale), -scale, scale - 1).astype(np.int64)
        if bits == 16:
            data = q.astype("<i2").tobytes()
        elif bits == 24:
            b = q.astype("<i4").view(np.uint8).reshape(-1, 4)[:, :3]
            data = b.tobytes()
        else:
            raise ValueError(bits)
        tag, decoded = 1, q.astype(np.float64) / scale
    block = channels * bits // 8
    if extensible:
        # cbSize 22, valid bits, channel mask, SubFormat GUID (format tag + KSDATAFORMAT suffix).
        fmt_body = struct.pack("<HHIIHHHHI", 0xFFFE, channels, rate, rate * block, block, bits, 22, bits, 0)
        fmt_body += struct.pack("<H", tag) + bytes.fromhex("000000001000800000aa00389b71")
    elif tag == 3:
        fmt_body = struct.pack("<HHIIHHH", tag, channels, rate, rate * block, block, bits, 0)
    else:
        fmt_body = struct.pack("<HHIIHH", tag, channels, rate, rate * block, block, bits)
    chunks = b"fmt " + struct.pack("<I", len(fmt_body)) + fmt_body
    chunks += b"LIST" + struct.pack("<I", 4) + b"INFO"  # an unknown chunk the parser skips
    chunks += b"data" + struct.pack("<I", len(data)) + data + (b"\0" if len(data) % 2 else b"")
    path.write_bytes(b"RIFF" + struct.pack("<I", 4 + len(chunks)) + b"WAVE" + chunks)
    return decoded.mean(axis=1).astype(np.float32)


def gen_images(ckpt: Path, out: Path, processor) -> tuple[list[dict], dict]:
    media_dir = out / "media"
    ip_tv = processor.image_processor
    ip_pil = AutoImageProcessor.from_pretrained(ckpt, backend="pil")
    patch, temporal, merge = ip_tv.patch_size, ip_tv.temporal_patch_size, ip_tv.merge_size
    cases, loaded = [], {}
    for i, case in enumerate(IMAGE_CASES):
        path = make_image_input(case, media_dir, 100 + i)
        img = ImageOps.exif_transpose(Image.open(path))
        img.load()
        rgb = np.asarray(convert_to_rgb(img))
        loaded[case["name"]] = img
        backends = ["torchvision"] + (["pil"] if case["name"] in PIL_BACKEND_CASES else [])
        for backend in backends:
            ip = ip_tv if backend == "torchvision" else ip_pil
            res = ip(images=[img], return_tensors="np")
            pv, grid = res["pixel_values"], [int(g) for g in res["image_grid_thw"][0]]
            hw = (grid[1] * patch, grid[2] * patch)
            resized = tv_resize(rgb[None], hw)[0] if backend == "torchvision" else pil_resize(rgb, hw)
            ours, our_grid = patchify(normalizer(ip, backend)(resized)[None], patch, temporal, merge)
            check_equal(f"image {case['name']} ({backend})", ours, pv)
            assert our_grid == grid, (our_grid, grid)
            suffix = "" if backend == "torchvision" else ".pil"
            save_png(media_dir / f"{case['name']}.resized{suffix}.png", resized)
            cases.append(
                dict(
                    name=case["name"],
                    backend=backend,
                    input=path.name,
                    resized=f"{case['name']}.resized{suffix}.png",
                    input_hw=list(case["hw"]),
                    resized_hw=list(hw),
                    grid=grid,
                    kwargs={},
                    pixel_values_shape=list(pv.shape),
                    pixel_values_sha256=f32_sha256(pv),
                )
            )
            print(f"image {case['name']:7s} {backend:11s} {case['hw']} -> {hw} grid {grid}")
    return cases, loaded


def normalizer(proc, backend: str = "torchvision"):
    """u8 (..., 3) -> f32 as HF computes rescale + normalize (CLIP mean/std
    here, unlike `real_cases.normalize_*`): torchvision fuses the rescale
    into f32 mean/std, PIL rescales in f64 first."""
    mean, std = np.asarray(proc.image_mean, np.float32), np.asarray(proc.image_std, np.float32)
    rescale = proc.rescale_factor
    if backend == "torchvision":
        inv = np.float32(1.0 / rescale)
        return lambda u8: (u8.astype(np.float32) - mean * inv) / (std * inv)
    return lambda u8: ((u8.astype(np.float64) * rescale).astype(np.float32) - mean) / std


def video_call_kwargs(sample: bool) -> dict:
    return dict(do_sample_frames=True, fps=VIDEO_FPS) if sample else dict(do_sample_frames=False)


def gen_videos(out: Path, processor) -> tuple[list[dict], dict]:
    media_dir = out / "media"
    vp = processor.video_processor
    patch, temporal, merge = vp.patch_size, vp.temporal_patch_size, vp.merge_size
    cases, loaded = [], {}
    for i, case in enumerate(VIDEO_CASES):
        h, w = case["hw"]
        frames = np.stack([synth(h, w, 1000 + 100 * i + f) for f in range(case["frames"])])
        frames_name = f"{case['name']}.frames.png"
        save_png(media_dir / frames_name, strip(frames))
        sample = case["fps"] > VIDEO_FPS
        metadata = dict(total_num_frames=len(frames), fps=case["fps"])
        if not sample:
            metadata["frames_indices"] = list(range(len(frames)))
        # The Omni processor overrides the video pixel range at call time
        # (`Qwen2_5OmniProcessor.videos_kwargs`: 128..768 merged patches per frame).
        res = vp(
            videos=[frames],
            video_metadata=[metadata],
            return_metadata=True,
            return_tensors="np",
            size=dict(processor.videos_kwargs["size"]),
            **video_call_kwargs(sample),
        )
        pv, grid = res["pixel_values_videos"], [int(g) for g in res["video_grid_thw"][0]]
        indices = [int(j) for j in res["video_metadata"][0].frames_indices]
        hw = (grid[1] * patch, grid[2] * patch)
        resized = tv_resize(frames[indices], hw)
        ours, our_grid = patchify(normalizer(vp)(resized), patch, temporal, merge)
        check_equal(f"video {case['name']}", ours, pv)
        assert our_grid == grid, (our_grid, grid)
        loaded[case["name"]] = (frames, metadata, sample)
        cases.append(
            dict(
                name=case["name"],
                frames=frames_name,
                num_frames=len(frames),
                frame_hw=[h, w],
                fps=case["fps"],
                sample=sample,
                indices=indices,
                resized_hw=list(hw),
                grid=grid,
                timestamps=[],
                kwargs={},
                pixel_values_shape=list(pv.shape),
                pixel_values_sha256=f32_sha256(pv),
            )
        )
        print(f"video {case['name']:7s} {len(frames)}x{case['hw']} @ {case['fps']} -> idx {indices} {hw} grid {grid}")
    return cases, loaded


def gen_audios(out: Path, processor) -> tuple[list[dict], dict]:
    fe = processor.feature_extractor
    assert type(fe).__name__ == "WhisperFeatureExtractor", type(fe).__name__
    cases, loaded, tensors = [], {}, {}
    for i, case in enumerate(AUDIO_CASES):
        channels = case.get("channels", 1)
        x = synth_audio(case["samples"], 2000 + i, channels=channels)
        if case.get("silent"):
            x[:] = 0.0
        wav = f"{case['name']}.wav"
        mono = write_wav(out / "media" / wav, x, case["format"], extensible=case.get("extensible", False))
        kwargs = case.get("kwargs", {})
        res = fe(mono, sampling_rate=fe.sampling_rate, padding="max_length", return_attention_mask=True, return_tensors="np", **kwargs)
        frames = int(res["attention_mask"][0].sum())
        feats = np.ascontiguousarray(res["input_features"][0][:, :frames], dtype=np.float32)
        tensors[case["name"]] = feats
        loaded[case["name"]] = mono
        cases.append(
            dict(
                name=case["name"],
                wav=wav,
                num_samples=case["samples"],
                channels=channels,
                format=str(case["format"]),
                sample_rate=fe.sampling_rate,
                kwargs=kwargs,
                frames=frames,
                grid=[frames, 1, 1],
                tokens=audio_tokens(frames),
                pixel_values_shape=list(feats.shape),
                pixel_values_sha256=f32_sha256(feats),
            )
        )
        print(f"audio {case['name']:7s} {case['samples']} samples x{channels} ({case['format']}) -> {frames} frames {kwargs}")
    safetensors.numpy.save_file(tensors, out / "audio.safetensors")
    return cases, loaded


def gen_chats(processor, images: dict, videos: dict, audios: dict) -> list[dict]:
    tok = processor.tokenizer
    cases = []
    for case in CHAT_CASES:
        kwargs = case.get("kwargs", {})
        rendered = processor.apply_chat_template(case["messages"], tokenize=False, **kwargs)
        imgs, vids, metas, auds, slots, sample = [], [], [], [], [], None
        for ref in case.get("media", []):
            parts = [p.split(":") for p in ref.split("+")]
            kind, name = parts[0]
            if kind == "image":
                imgs.append(images[name])
            elif kind == "audio":
                auds.append(audios[name])
                slots.append(None)
            else:
                frames, metadata, s = videos[name]
                assert sample in (None, s), "one sampling mode per chat case"
                sample = s
                vids.append(frames)
                metas.append(dict(metadata))
                if len(parts) > 1:
                    auds.append(audios[parts[1][1]])
                    slots.append(len(vids) - 1)
        call = dict(text=[rendered], return_tensors="np")
        if imgs:
            call["images"] = imgs
        if vids:
            call.update(videos=vids, video_metadata=metas, **video_call_kwargs(sample))
        if auds:
            call.update(audio=auds, sampling_rate=16000)
        if any(s is not None for s in slots):
            call.update(load_audio_from_video=True, audio_from_video_indices=slots)
        ids = [int(t) for t in processor(**call)["input_ids"][0]]
        expanded = tok.decode(ids, skip_special_tokens=False)
        assert tok(expanded, add_special_tokens=False)["input_ids"] == ids, f"{case['name']}: expanded text does not re-tokenize"
        cases.append(
            dict(
                name=case["name"],
                messages=case["messages"],
                tools=None,
                kwargs=kwargs,
                media=case.get("media", []),
                rendered=rendered,
                expanded=expanded,
                input_ids=ids,
            )
        )
        print(f"chat  {case['name']:20s} rendered {len(rendered):5d} chars, {len(ids):5d} ids")
    return cases


def gen_processor(ckpt: Path, out: Path) -> None:
    if out.exists():
        shutil.rmtree(out)
    (out / "media").mkdir(parents=True)
    (out / "processor").mkdir()
    for f in PROCESSOR_FILES:
        shutil.copy(ckpt / f, out / "processor" / f)
    processor = AutoProcessor.from_pretrained(ckpt)
    assert type(processor).__name__ == "Qwen2_5OmniProcessor", type(processor).__name__
    image_cases, images = gen_images(ckpt, out, processor)
    video_cases, videos = gen_videos(out, processor)
    audio_cases, audios = gen_audios(out, processor)
    chat_cases = gen_chats(processor, images, videos, audios)
    cases = dict(resize=[], images=image_cases, videos=video_cases, audios=audio_cases, chats=chat_cases)
    (out / "cases.json").write_text(json.dumps(cases, indent=1, ensure_ascii=False) + "\n")
    files = sorted(p for p in out.rglob("*") if p.is_file() and p.name != "MANIFEST.json")
    manifest = dict(
        family="qwen2_5_omni",
        seed=SEED,
        checkpoint=checkpoint_info(ckpt),
        generator=dict(
            script="tools/fixtures/gen_omni_fixtures.py",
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


# ---------------------------------------------------------- real checkpoint

PROCESSOR_FIXTURE = "processor/qwen2.5-omni"
REQUESTS = {"request_image": "image", "request_audio": "audio", "request_video_audio": "video_audio"}


def request_cases(vc: dict) -> list[dict]:
    """Processor-fixture chats: HF `input_ids`, pixel values rebuilt from the
    recorded resized frames and HF log-mel features, both checked against the
    recorded sha256."""
    root = Path(__file__).resolve().parents[2] / "fixtures" / PROCESSOR_FIXTURE
    fx = json.loads((root / "cases.json").read_text())
    feats = safetensors.numpy.load_file(root / "audio.safetensors")
    patch, temporal, merge = vc["patch_size"], vc["temporal_patch_size"], vc["spatial_merge_size"]
    pp = json.loads((root / "processor" / "preprocessor_config.json").read_text())
    norm = normalizer(argparse.Namespace(rescale_factor=1 / 255, **{k: pp[k] for k in ["image_mean", "image_std"]}))
    chats = {c["name"]: c for c in fx["chats"]}
    by_kind = {
        "image": {c["name"]: c for c in fx["images"] if c["backend"] == "torchvision"},
        "video": {c["name"]: c for c in fx["videos"]},
        "audio": {c["name"]: c for c in fx["audios"]},
    }
    cases = []
    for name, chat_name in REQUESTS.items():
        chat = chats[chat_name]
        media, use_audio_in_video = [], False
        for ref in chat["media"]:
            parts = ref.split("+")
            use_audio_in_video |= len(parts) > 1
            for part in parts:
                kind, ref_name = part.split(":")
                mc = by_kind[kind][ref_name]
                if kind == "audio":
                    pixels, grid = feats[ref_name], mc["grid"]
                elif kind == "video":
                    h, w = mc["frame_hw"]
                    frames = np.asarray(Image.open(root / "media" / mc["frames"]).convert("RGB")).reshape(-1, h, w, 3)
                    resized = tv_resize(frames[mc["indices"]], tuple(mc["resized_hw"]))
                    pixels, grid = patchify(norm(resized), patch, temporal, merge)
                else:
                    h, w = mc["resized_hw"]
                    frames = np.asarray(Image.open(root / "media" / mc["resized"]).convert("RGB")).reshape(-1, h, w, 3)
                    pixels, grid = patchify(norm(frames), patch, temporal, merge)
                if grid != mc["grid"] or f32_sha256(pixels) != mc["pixel_values_sha256"]:
                    raise SystemExit(f"{name}: {part} does not reproduce the processor fixture's inputs")
                media.append(dict(modality=kind, grid=grid, pixels=pixels))
        request = dict(fixture=PROCESSOR_FIXTURE, chat=chat_name)
        cases.append(dict(name=name, ids=list(chat["input_ids"]), media=media, request=request, use_audio_in_video=use_audio_in_video))
    return cases


@torch.no_grad()
def gen_real(checkpoint: Path, layers: int, out_dir: Path, attn: str) -> None:
    cfg_json = json.loads((checkpoint / "config.json").read_text())
    text_cfg = cfg_json["thinker_config"]["text_config"]
    if not 0 < layers <= text_cfg["num_hidden_layers"]:
        raise SystemExit(f"--layers {layers} not in 1..={text_cfg['num_hidden_layers']}")
    text_cfg["num_hidden_layers"] = layers
    if "layer_types" in text_cfg:
        text_cfg["layer_types"] = text_cfg["layer_types"][:layers]
    cfg = AutoConfig.from_pretrained(checkpoint).thinker_config
    cfg.text_config.num_hidden_layers = layers
    if getattr(cfg.text_config, "layer_types", None):
        cfg.text_config.layer_types = cfg.text_config.layer_types[:layers]
    # The thinker alone (the full model's loader also wants the talker's `spk_dict.pt`).
    model = Qwen2_5OmniThinkerForConditionalGeneration.from_pretrained(
        checkpoint, config=cfg, dtype=torch.float32, attn_implementation=attn, key_mapping={r"^thinker\.": ""}
    ).eval()
    thinker = cfg_json["thinker_config"]
    vc = dict(thinker["vision_config"])
    vc.setdefault("in_channels", 3)
    tok = tokens_of(thinker)
    rng = np.random.default_rng(SEED)
    text_vocab = min(tok.values()) - 16
    text = lambda n: rng.integers(0, text_vocab, n).tolist()  # noqa: E731
    pixels = lambda rows, dim: rng.uniform(-1.0, 1.0, (rows, dim)).astype(np.float32)  # noqa: E731
    mel_bins = thinker["audio_config"]["num_mel_bins"]
    mel = lambda frames: rng.uniform(-1.0, 1.0, (mel_bins, frames)).astype(np.float32)  # noqa: E731
    cases = []
    for name, parts in REAL_SPECS.items():
        case = build_case(parts, vc, tok, text, pixels, mel)
        case.update(name=name, decode=text(DECODE_TOKENS))
        cases.append(case)
    temporal = vc["temporal_patch_size"]
    results = []
    for case in cases + request_cases(vc):
        if "request" in case:
            case["decode"] = greedy(model, case, real_cases.GREEDY_TOKENS, temporal)
        tensors = run_case(model, case, case["decode"], temporal)
        results.append((case, {k: v.contiguous().numpy() for k, v in tensors.items()}))
        print(f"  {case['name']}: {len(case['ids'])} + {len(case['decode'])} tokens")
    real_cases.write_fixture(
        out_dir,
        "qwen2_5_omni",
        cfg_json,
        checkpoint,
        dict(
            oracle="hf",
            script="tools/fixtures/gen_omni_fixtures.py",
            transformers=transformers.__version__,
            torch=torch.__version__,
            attn_implementation=attn,
            dtype="float32",
            layers=layers,
        ),
        results,
        placeholder_tokens=tok,
    )


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--checkpoint", type=Path, help="Qwen2.5-Omni snapshot directory (HF format)")
    ap.add_argument("--processor", action="store_true", help="processor fixture (needs --checkpoint)")
    ap.add_argument("--layers", type=int, default=4, help="text layers kept with --checkpoint")
    ap.add_argument("--attn", choices=["eager", "sdpa"], default="eager")
    args = ap.parse_args()
    torch.use_deterministic_algorithms(True)
    if args.processor:
        if args.checkpoint is None:
            raise SystemExit("--processor needs --checkpoint")
        gen_processor(args.checkpoint.expanduser(), args.out or Path("fixtures/processor/qwen2.5-omni"))
    elif args.checkpoint:
        if args.out is None:
            raise SystemExit("--checkpoint needs --out (e.g. fixtures/hf/<name>)")
        gen_real(args.checkpoint.expanduser(), args.layers, args.out, args.attn)
    else:
        gen_tiny(args.out or Path("fixtures"))


if __name__ == "__main__":
    main()
