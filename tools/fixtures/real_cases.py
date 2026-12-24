from __future__ import annotations

import hashlib
import json
import platform
from pathlib import Path

import numpy as np
import safetensors.numpy
from PIL import Image

SEED = 20270113
SPECS: dict[str, list] = {
    "text": [17],
    "image": [5, ("image", (1, 8, 12)), 7],
    "two_images": [3, ("image", (1, 4, 4)), 4, ("image", (1, 6, 10)), 5],
    "video": [4, ("video", (2, 4, 6)), 6],
    "image_video": [2, ("image", (1, 4, 8)), 3, ("video", (2, 4, 4)), 4],
}
DECODE_TOKENS = 3

PROCESSOR_FIXTURE = "processor/qwen3-vl"
REQUESTS = {
    "request_image": "image",
    "request_two_images": "two_images_vision_id",
    "request_video": "video",
    "request_image_video": "system_list_image_sampled_video",
}
GREEDY_TOKENS = 8


def checkpoint_info(path: Path) -> dict:
    path = path.resolve()
    parts = path.parts
    info = dict(repo=None, revision=None, path=str(path))
    if "snapshots" in parts:
        i = parts.index("snapshots")
        repo_dir = parts[i - 1]
        if repo_dir.startswith("models--"):
            info["repo"] = repo_dir[len("models--") :].replace("--", "/")
        info["revision"] = parts[i + 1] if i + 1 < len(parts) else None
    return info


def truncated_config(path: Path, layers: int) -> dict:
    cfg = json.loads((path / "config.json").read_text())
    text = cfg.setdefault("text_config", {})
    total = text.get("num_hidden_layers", cfg.get("num_hidden_layers"))
    if not 0 < layers <= total:
        raise SystemExit(f"--layers {layers} not in 1..={total}")
    text["num_hidden_layers"] = layers
    if "num_hidden_layers" in cfg:
        cfg["num_hidden_layers"] = layers
    return cfg


def tokens(cfg: dict) -> dict:
    return dict(
        vision_start=cfg["vision_start_token_id"],
        vision_end=cfg["vision_end_token_id"],
        image=cfg["image_token_id"],
        video=cfg["video_token_id"],
    )


def build_cases(cfg: dict) -> list[dict]:
    rng = np.random.default_rng(SEED)
    vc = cfg["vision_config"]
    tok = tokens(cfg)
    text_vocab = min(tok.values()) - 16
    m2 = vc["spatial_merge_size"] ** 2
    patch_dim = vc["in_channels"] * vc["temporal_patch_size"] * vc["patch_size"] ** 2

    def text(n: int) -> list[int]:
        return rng.integers(0, text_vocab, n).tolist()

    cases = []
    for name, parts in SPECS.items():
        ids: list[int] = []
        media = []
        for part in parts:
            if isinstance(part, int):
                ids += text(part)
                continue
            kind, (t, h, w) = part
            pixels = rng.uniform(-1.0, 1.0, (t * h * w, patch_dim)).astype(np.float32)
            media.append(dict(modality=kind, grid=[t, h, w], pixels=pixels))
            per_frame = h * w // m2
            if kind == "image":
                ids += [tok["vision_start"]] + [tok["image"]] * (t * per_frame) + [tok["vision_end"]]
            else:
                for _ in range(t):
                    ids += text(2)
                    ids += [tok["vision_start"]] + [tok["video"]] * per_frame + [tok["vision_end"]]
        cases.append(dict(name=name, ids=ids, media=media, decode=text(DECODE_TOKENS)))
    return cases


def normalize_torch(u8: np.ndarray) -> np.ndarray:
    c = np.float32(127.5)
    return (u8.astype(np.float32) - c) / c


def normalize_pil(u8: np.ndarray) -> np.ndarray:
    x = (u8.astype(np.float64) * (1 / 255)).astype(np.float32)
    return (x - np.float32(0.5)) / np.float32(0.5)


def patchify(frames: np.ndarray, patch: int, temporal: int, merge: int) -> tuple[np.ndarray, list[int]]:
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


def request_cases(cfg: dict) -> list[dict]:
    root = Path(__file__).resolve().parents[2] / "fixtures" / PROCESSOR_FIXTURE
    fx = json.loads((root / "cases.json").read_text())
    vc = cfg["vision_config"]
    patch, temporal, merge = vc["patch_size"], vc["temporal_patch_size"], vc["spatial_merge_size"]
    chats = {c["name"]: c for c in fx["chats"]}
    by_kind = {
        "image": {c["name"]: c for c in fx["images"] if c["backend"] == "torchvision"},
        "video": {c["name"]: c for c in fx["videos"]},
    }
    cases = []
    for name, chat_name in REQUESTS.items():
        chat = chats[chat_name]
        media = []
        for ref in chat["media"]:
            kind, ref_name = ref.split(":")
            mc = by_kind[kind][ref_name]
            h, w = mc["resized_hw"]
            frames = np.asarray(Image.open(root / "media" / mc["resized"]).convert("RGB")).reshape(-1, h, w, 3)
            pixels, grid = patchify(normalize_torch(frames), patch, temporal, merge)
            if grid != mc["grid"] or f32_sha256(pixels) != mc["pixel_values_sha256"]:
                raise SystemExit(f"{name}: {ref} does not reproduce the processor fixture's pixel values")
            media.append(dict(modality=kind, grid=grid, pixels=pixels))
        request = dict(fixture=PROCESSOR_FIXTURE, chat=chat_name)
        cases.append(dict(name=name, ids=list(chat["input_ids"]), media=media, request=request))
    return cases


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_fixture(
    out_dir: Path,
    family: str,
    cfg: dict,
    checkpoint: Path,
    generator: dict,
    results: list[tuple[dict, dict[str, np.ndarray]]],
    placeholder_tokens: dict | None = None,
) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    for old in out_dir.glob("case_*.safetensors"):
        old.unlink()
    (out_dir / "config.json").write_text(json.dumps(cfg, indent=2) + "\n")
    cases = []
    for case, tensors in results:
        path = out_dir / f"case_{case['name']}.safetensors"
        safetensors.numpy.save_file({k: np.ascontiguousarray(v) for k, v in tensors.items()}, path)
        prompt_len = len(case["ids"])
        entry = dict(
            name=case["name"],
            file=path.name,
            prompt_len=prompt_len,
            total_len=prompt_len + len(case["decode"]),
            media=[dict(modality=m["modality"], grid=m["grid"]) for m in case["media"]],
        )
        if "request" in case:
            entry.update(request=case["request"], decode="greedy")
        cases.append(entry)
    files = sorted(p for p in out_dir.iterdir() if p.name != "MANIFEST.json")
    manifest = dict(
        family=family,
        seed=SEED,
        checkpoint=checkpoint_info(checkpoint),
        generator=dict(python=platform.python_version(), numpy=np.__version__, **generator),
        tokens=placeholder_tokens if placeholder_tokens is not None else tokens(cfg),
        cases=cases,
        sha256={p.name: sha256(p) for p in files},
    )
    (out_dir / "MANIFEST.json").write_text(json.dumps(manifest, indent=2) + "\n")
    size = sum(p.stat().st_size for p in files) / 1e6
    print(f"wrote {out_dir} ({size:.1f} MB, {len(cases)} cases)")
