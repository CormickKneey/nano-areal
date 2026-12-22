"""Loopback-only MLX fallback supporting text and single-image Qwen3-VL prompts."""

from __future__ import annotations

import argparse
import asyncio
import math
import os
import secrets
import uuid
from contextlib import contextmanager, nullcontext
from pathlib import Path

from fastapi import FastAPI, Header, HTTPException

from nano_areal.engine.multimodal import has_images, prepare_single_image


def to_mx_array(value, mx):
    """Convert an MLX array, PyTorch tensor, or array-like to `mx.array`."""
    if isinstance(value, mx.array):
        return value
    if hasattr(value, "detach"):
        return mx.array(value.detach().cpu().numpy())
    import numpy as np

    return mx.array(np.asarray(value))


def prepare_completion_inputs(processor, messages: list[dict], tools=None):
    """Prepare prompt token IDs and optional single-image tensors for MLX."""
    if has_images(messages):
        return prepare_single_image(processor, messages, tools=tools)

    normalized: list[dict] = []
    for item in messages:
        content = item.get("content", "")
        if isinstance(content, str):
            normalized.append(item)
        elif isinstance(content, list):
            parts = []
            for block in content:
                if isinstance(block, dict) and block.get("type") == "text":
                    parts.append(str(block.get("text", "")))
                else:
                    raise ValueError("Unsupported non-text content block without image")
            normalized.append({**item, "content": "\n".join(parts)})
        else:
            raise ValueError("Message content must be a string or content block list")

    tokenizer = getattr(processor, "tokenizer", processor)
    prompt_ids = tokenizer.apply_chat_template(
        normalized,
        tools=tools,
        tokenize=True,
        add_generation_prompt=True,
        return_dict=False,
    )
    return prompt_ids, None, None


def should_reject_unparsed_tool_call(content: str, tools=None) -> bool:
    """Only reject `<tool_call>` emissions when the caller actually supplied tools."""
    return bool(tools) and "<tool_call>" in (content or "")


def resolve_sampling_params(body: dict) -> dict:
    """Validate and normalize OpenAI/MLX sampling parameters from a request body."""
    raw_temp = body.get("temperature", 1.0)
    temperature = float(1.0 if raw_temp is None else raw_temp)
    if not math.isfinite(temperature) or temperature < 0.0 or temperature > 2.0:
        raise ValueError("temperature must be a finite float in [0.0, 2.0]")

    raw_top_p = body.get("top_p", 1.0)
    top_p = float(1.0 if raw_top_p is None else raw_top_p)
    if not math.isfinite(top_p) or top_p <= 0.0 or top_p > 1.0:
        raise ValueError("top_p must be a finite float in (0.0, 1.0]")

    raw_top_k = body.get("top_k", 0)
    top_k = 0 if raw_top_k is None else int(raw_top_k)
    if top_k < 0:
        top_k = 0

    raw_min_p = body.get("min_p", 0.0)
    min_p = float(0.0 if raw_min_p is None else raw_min_p)
    if not math.isfinite(min_p) or min_p < 0.0 or min_p >= 1.0:
        raise ValueError("min_p must be a finite float in [0.0, 1.0)")

    raw_rep = body.get("repetition_penalty")
    repetition_penalty: float | None = None
    if raw_rep is not None:
        repetition_penalty = float(raw_rep)
        if not math.isfinite(repetition_penalty) or repetition_penalty < 1.0:
            raise ValueError("repetition_penalty must be a finite float >= 1.0")

    return {
        "temperature": temperature,
        "top_p": top_p,
        "top_k": top_k,
        "min_p": min_p,
        "repetition_penalty": repetition_penalty,
    }


def parse_bool_header(value: str | None) -> bool:
    """Return True when an HTTP toggle header is set to a truthy value."""
    return (value or "").strip().lower() in {"1", "true", "yes"}


def iter_lora_modules(model) -> list:
    """Return all LoRA modules on `model` exposing `lora_a`, `lora_b`, and `scale`."""
    found: list = []
    seen: set[int] = set()
    named_fn = getattr(model, "named_modules", None)
    if callable(named_fn):
        for _, mod in named_fn():
            if (
                id(mod) not in seen
                and hasattr(mod, "lora_a")
                and hasattr(mod, "lora_b")
                and hasattr(mod, "scale")
            ):
                seen.add(id(mod))
                found.append(mod)
        if found:
            return found

    lm = getattr(model, "language_model", None)
    inner = getattr(lm, "model", lm)
    layers = getattr(inner, "layers", None) or ()
    for layer in layers:
        attn = getattr(layer, "self_attn", None)
        if attn is None:
            continue
        for name in ("q_proj", "v_proj", "k_proj", "o_proj"):
            mod = getattr(attn, name, None)
            if (
                mod is not None
                and id(mod) not in seen
                and hasattr(mod, "lora_a")
                and hasattr(mod, "lora_b")
                and hasattr(mod, "scale")
            ):
                seen.add(id(mod))
                found.append(mod)
    return found


@contextmanager
def temporary_lora_scale(model, scale: float):
    """Temporarily set `scale` on all LoRA modules (e.g. 0.0 for base-model pass).

    Caller must hold `gen_lock` so concurrent requests and adapter reloads never
    observe the temporary scale. Original scales are always restored in `finally`.
    """
    modules = iter_lora_modules(model)
    saved = [(mod, mod.scale) for mod in modules]
    try:
        for mod, _ in saved:
            mod.scale = float(scale)
        yield modules
    finally:
        for mod, orig_scale in saved:
            mod.scale = orig_scale


def reset_multimodal_rope_state(model) -> None:
    """Clear cached Qwen3-VL mRoPE state before a new generation."""
    for target in (model, getattr(model, "language_model", None)):
        if target is None:
            continue
        if hasattr(target, "_position_ids"):
            target._position_ids = None
        if hasattr(target, "_rope_deltas"):
            target._rope_deltas = None


def collect_tokens(chunks) -> dict:
    text, tokens, logprobs = [], [], []
    final = None
    for chunk in chunks:
        text.append(chunk.text)
        if chunk.finish_reason is None or (
            chunk.token_ids and len(chunk.token_ids) > len(tokens)
        ):
            if chunk.token is not None:
                tokens.append(int(chunk.token))
                logprobs.append(float(chunk.logprobs.reshape(-1)[chunk.token].item()))
        if chunk.finish_reason is not None:
            final = chunk
    if final is None or tokens != final.token_ids:
        raise ValueError("MLX terminal token IDs disagree with collected tokens")
    if not tokens or len(tokens) != final.generation_tokens:
        raise ValueError("MLX token count mismatch")
    if not all(math.isfinite(value) and value <= 0 for value in logprobs):
        raise ValueError("MLX returned invalid logprobs")
    return {
        "text": "".join(text),
        "tokens": tokens,
        "logprobs": logprobs,
        "finish_reason": final.finish_reason,
        "prompt_tokens": final.prompt_tokens,
    }


def create_app(model_path: Path, adapter_path: Path, max_context: int = 2048):
    import mlx.core as mx
    from mlx_vlm import load, stream_generate
    from mlx_vlm.trainer.peft.lora_layers import LoRALinear

    model, processor = load(str(model_path.resolve()))
    mx.random.seed(42)
    tokenizer = processor.tokenizer
    for layer in model.language_model.model.layers:
        for name in ("q_proj", "v_proj"):
            attention = layer.self_attn
            setattr(
                attention,
                name,
                LoRALinear.from_base(
                    getattr(attention, name),
                    r=8,
                    scale=2.0,
                    dropout=0.0,
                ),
            )
    mx.eval(model.parameters())
    model.eval()
    app = FastAPI(title="nano-areal MLX fallback (text + single-image VLM)")
    version = 0
    admin_key = os.environ["NANO_MLX_ADMIN_KEY"]
    gen_lock = asyncio.Lock()

    @app.get("/health")
    async def health():
        return {
            "backend": "mlx-vlm-fallback",
            "policy_version": version,
            "mlx_active_bytes": mx.get_active_memory(),
            "mlx_peak_bytes": mx.get_peak_memory(),
        }

    @app.post("/admin/adapters")
    async def adapters(body: dict, x_admin_key: str = Header(default="")):
        nonlocal version
        if not secrets.compare_digest(admin_key, x_admin_key):
            raise HTTPException(401, "Invalid admin key")
        if body.get("version") != version + 1:
            raise HTTPException(409, "Adapter version must advance by exactly one")
        weights = mx.load(str(adapter_path))
        expected = {
            f"language_model.model.layers.{index}.self_attn.{name}.{suffix}"
            for index in range(len(model.language_model.model.layers))
            for name in ("q_proj", "v_proj")
            for suffix in ("lora_a", "lora_b")
        }
        if set(weights) != expected:
            raise HTTPException(400, "Adapter keys do not match language-only LoRA")
        async with gen_lock:
            model.load_weights(list(weights.items()), strict=False)
            mx.eval(model.parameters())
            mx.clear_cache()
            version = body["version"]
        return {"policy_version": version, "adapter_tensors": len(weights)}

    @app.post("/v1/chat/completions")
    async def completion(
        body: dict,
        x_use_base_model: str | None = Header(
            default=None, alias="X-Use-Base-Model"
        ),
    ):
        messages = body.get("messages", [])
        if body.get("stream"):
            raise HTTPException(400, "Streaming is provided by the Messages proxy")
        try:
            prompt_ids, pixel_values, image_grid_thw = prepare_completion_inputs(
                processor, messages, body.get("tools")
            )
        except (ValueError, OSError, KeyError) as error:
            raise HTTPException(400, str(error)) from error
        raw_max_tokens = body.get("max_tokens", 32)
        max_tokens = int(32 if raw_max_tokens is None else raw_max_tokens)
        try:
            sampling = resolve_sampling_params(body)
        except (TypeError, ValueError) as error:
            raise HTTPException(400, str(error)) from error
        if max_tokens < 1 or len(prompt_ids) + max_tokens > max_context:
            raise HTTPException(400, "Request exceeds the fallback context budget")
        gen_kwargs = {
            "input_ids": mx.array([prompt_ids]),
            "max_tokens": max_tokens,
            "temperature": sampling["temperature"],
            "top_p": sampling["top_p"],
            "top_k": sampling["top_k"],
            "min_p": sampling["min_p"],
            "logits_processors": [lambda tokens, logits: logits.astype(mx.float32)],
        }
        if sampling["repetition_penalty"] is not None:
            gen_kwargs["repetition_penalty"] = sampling["repetition_penalty"]
        if pixel_values is not None and image_grid_thw is not None:
            gen_kwargs["pixel_values"] = to_mx_array(pixel_values, mx)
            gen_kwargs["image_grid_thw"] = to_mx_array(image_grid_thw, mx)
            gen_kwargs["mask"] = mx.ones((1, len(prompt_ids)), dtype=mx.int32)
        use_base_model = parse_bool_header(x_use_base_model)
        async with gen_lock:
            reset_multimodal_rope_state(model)
            lora_ctx = (
                temporary_lora_scale(model, 0.0)
                if use_base_model
                else nullcontext()
            )
            with lora_ctx:
                result = collect_tokens(
                    stream_generate(
                        model,
                        processor,
                        "",
                        **gen_kwargs,
                    )
                )
        if result["prompt_tokens"] != len(prompt_ids):
            raise HTTPException(500, "Prepared prompt token count mismatch")
        content = result["text"]
        if should_reject_unparsed_tool_call(content, body.get("tools")):
            raise HTTPException(422, "Fallback tool-call parsing is not implemented")
        return {
            "id": "mlx-" + uuid.uuid4().hex,
            "object": "chat.completion",
            "created": 0,
            "model": body.get("model", "default"),
            "choices": [
                {
                    "index": 0,
                    "message": {"role": "assistant", "content": content},
                    "finish_reason": result["finish_reason"],
                    "logprobs": {
                        "content": [
                            {
                                "token": tokenizer.decode([token]),
                                "logprob": value,
                                "bytes": None,
                                "top_logprobs": [],
                            }
                            for token, value in zip(
                                result["tokens"], result["logprobs"]
                            )
                        ]
                    },
                }
            ],
            "usage": {
                "prompt_tokens": len(prompt_ids),
                "completion_tokens": len(result["tokens"]),
                "total_tokens": len(prompt_ids) + len(result["tokens"]),
            },
            "nano_areal": {
                "prompt_token_ids": prompt_ids,
                "completion_token_ids": result["tokens"],
                "token_logprobs": result["logprobs"],
                "policy_version": 0 if use_base_model else version,
                "use_base_model": use_base_model,
            },
        }

    return app


def main():
    import uvicorn

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-path", type=Path, required=True)
    parser.add_argument("--adapter-path", type=Path, required=True)
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--max-context", type=int, default=2048)
    args = parser.parse_args()
    uvicorn.run(
        create_app(args.model_path, args.adapter_path, args.max_context),
        host="127.0.0.1",
        port=args.port,
        log_level="warning",
    )


if __name__ == "__main__":
    main()
