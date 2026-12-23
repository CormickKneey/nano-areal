#!/usr/bin/env python3
"""Make fixtures/tiny-qwen3-vl and fixtures/tiny-qwen2.5-omni servable HF
checkpoint directories.

Adds the text-side files the tiny random models lack: a byte-level BPE
tokenizer whose special tokens sit at the ids the tiny configs use (vision
498-501, Omni audio 502-504, all ids < vocab 512), the real chat template,
and processor configs scaled to the tiny ViT (patch 8, merge 2) — for Omni
plus the Whisper feature-extractor keys of the released checkpoint.
Standard library only; output is deterministic.

    python3 tools/fixtures/gen_tiny_serving.py
"""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "fixtures" / "tiny-qwen3-vl"
TEMPLATE_SRC = ROOT / "fixtures" / "processor" / "qwen3-vl" / "processor" / "chat_template.json"
OMNI_OUT = ROOT / "fixtures" / "tiny-qwen2.5-omni"
OMNI_SRC = ROOT / "fixtures" / "processor" / "qwen2.5-omni" / "processor"

# (id, content, special) — Qwen2 marks the tool/think tags non-special so they
# survive skip_special_tokens.
SPECIAL = [
    (256, "<|endoftext|>", True),
    (257, "<|im_start|>", True),
    (258, "<|im_end|>", True),
    (259, "<tool_call>", False),
    (260, "</tool_call>", False),
    (261, "<tool_response>", False),
    (262, "</tool_response>", False),
    (263, "<think>", False),
    (264, "</think>", False),
    (265, "<|vision_pad|>", True),
    (498, "<|vision_start|>", True),
    (499, "<|vision_end|>", True),
    (500, "<|image_pad|>", True),
    (501, "<|video_pad|>", True),
]

OMNI_SPECIAL = [
    (256, "<|endoftext|>", True),
    (257, "<|im_start|>", True),
    (258, "<|im_end|>", True),
    (498, "<|vision_bos|>", True),
    (499, "<|vision_eos|>", True),
    (500, "<|IMAGE|>", True),
    (501, "<|VIDEO|>", True),
    (502, "<|AUDIO|>", True),
    (503, "<|audio_bos|>", True),
    (504, "<|audio_eos|>", True),
]


def bytes_to_unicode() -> dict[int, str]:
    """GPT-2 byte -> printable character table (ByteLevel pre-tokenizer)."""
    bs = list(range(ord("!"), ord("~") + 1)) + list(range(ord("¡"), ord("¬") + 1)) + list(range(ord("®"), ord("ÿ") + 1))
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return {b: chr(c) for b, c in zip(bs, cs)}


def tokenizer_json(special: list) -> dict:
    vocab = {ch: b for b, ch in sorted(bytes_to_unicode().items())}
    for i, tok, _ in special:
        vocab[tok] = i
    byte_level = {"type": "ByteLevel", "add_prefix_space": False, "trim_offsets": False, "use_regex": False}
    return {
        "version": "1.0",
        "truncation": None,
        "padding": None,
        "added_tokens": [
            {
                "id": i,
                "content": tok,
                "single_word": False,
                "lstrip": False,
                "rstrip": False,
                "normalized": False,
                "special": sp,
            }
            for i, tok, sp in special
        ],
        "normalizer": {"type": "NFC"},
        "pre_tokenizer": byte_level,
        "post_processor": byte_level,
        "decoder": byte_level,
        "model": {
            "type": "BPE",
            "dropout": None,
            "unk_token": None,
            "continuing_subword_prefix": "",
            "end_of_word_suffix": "",
            "fuse_unk": False,
            "byte_fallback": False,
            "ignore_merges": False,
            "vocab": vocab,
            "merges": [],
        },
    }


def tokenizer_config(special: list) -> dict:
    return {
        "add_bos_token": False,
        "add_prefix_space": False,
        "added_tokens_decoder": {
            str(i): {
                "content": tok,
                "lstrip": False,
                "normalized": False,
                "rstrip": False,
                "single_word": False,
                "special": sp,
            }
            for i, tok, sp in special
        },
        "bos_token": None,
        "clean_up_tokenization_spaces": False,
        "eos_token": "<|im_end|>",
        "errors": "replace",
        "model_max_length": 4096,
        "pad_token": "<|endoftext|>",
        "split_special_tokens": False,
        "tokenizer_class": "Qwen2Tokenizer",
        "unk_token": None,
    }


def processor_config(kind: str) -> dict:
    # Tiny ViT: patch 8, merge 2 -> one merged token per 16x16 pixels.
    common = {
        "patch_size": 8,
        "temporal_patch_size": 2,
        "merge_size": 2,
        "image_mean": [0.5, 0.5, 0.5],
        "image_std": [0.5, 0.5, 0.5],
        "processor_class": "Qwen3VLProcessor",
    }
    if kind == "image":
        return {"size": {"longest_edge": 128 * 128, "shortest_edge": 32 * 32}, **common,
                "image_processor_type": "Qwen2VLImageProcessorFast"}
    return {"size": {"longest_edge": 4 * 64 * 64, "shortest_edge": 2 * 32 * 32}, **common,
            "fps": 2.0, "min_frames": 2, "max_frames": 8,
            "video_processor_type": "Qwen3VLVideoProcessor"}


def omni_processor_config() -> dict:
    # The released Whisper keys; Qwen2-VL image keys scaled to the tiny ViT.
    # (Videos use the Omni processor's fixed 128..768 * 28 * 28 pixel range.)
    cfg = json.loads((OMNI_SRC / "preprocessor_config.json").read_text())
    cfg.update({"patch_size": 8, "min_pixels": 32 * 32, "max_pixels": 128 * 128,
                "image_mean": [0.5, 0.5, 0.5], "image_std": [0.5, 0.5, 0.5]})
    return cfg


def write_json(path: Path, value: dict) -> None:
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n")


def main() -> None:
    template = json.loads(TEMPLATE_SRC.read_text())["chat_template"]
    (OUT / "chat_template.jinja").write_text(template)
    write_json(OUT / "tokenizer.json", tokenizer_json(SPECIAL))
    write_json(OUT / "tokenizer_config.json", tokenizer_config(SPECIAL))
    write_json(OUT / "preprocessor_config.json", processor_config("image"))
    write_json(OUT / "video_preprocessor_config.json", processor_config("video"))
    print(f"wrote serving files to {OUT.relative_to(ROOT)}")

    omni_template = json.loads((OMNI_SRC / "chat_template.json").read_text())["chat_template"]
    (OMNI_OUT / "chat_template.jinja").write_text(omni_template)
    write_json(OMNI_OUT / "tokenizer.json", tokenizer_json(OMNI_SPECIAL))
    write_json(OMNI_OUT / "tokenizer_config.json", tokenizer_config(OMNI_SPECIAL))
    write_json(OMNI_OUT / "preprocessor_config.json", omni_processor_config())
    print(f"wrote serving files to {OMNI_OUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
