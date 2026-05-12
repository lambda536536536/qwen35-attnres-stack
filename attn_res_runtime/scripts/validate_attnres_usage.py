#!/usr/bin/env python3
"""Validate that a merged Qwen3.5 AttnRes model uses AttnRes at runtime."""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import torch
from safetensors import safe_open

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))


def read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def iter_safetensor_paths(model_path: Path) -> list[Path]:
    paths = sorted(model_path.glob("*.safetensors"))
    if not paths:
        raise FileNotFoundError(f"No safetensors files found in {model_path}")
    return paths


def layer_id_from_key(key: str) -> int | None:
    match = re.search(r"\.layers\.(\d+)\.", key)
    return int(match.group(1)) if match else None


def inspect_weights(model_path: Path) -> dict[str, Any]:
    config = read_json(model_path / "config.json")
    text_config = config.get("text_config", config)
    num_layers = int(text_config["num_hidden_layers"])
    n_blocks = int(text_config.get("attn_res_n_blocks", num_layers))
    block_size = num_layers // n_blocks if n_blocks else None

    pseudo_query: list[dict[str, Any]] = []
    all_keys = 0
    for st_path in iter_safetensor_paths(model_path):
        with safe_open(st_path, framework="pt", device="cpu") as handle:
            for key in handle.keys():
                all_keys += 1
                if "attn_res" not in key or "pseudo_query" not in key:
                    continue
                tensor = handle.get_tensor(key).float()
                pseudo_query.append(
                    {
                        "key": key,
                        "layer": layer_id_from_key(key),
                        "shape": list(tensor.shape),
                        "l2_norm": float(torch.linalg.vector_norm(tensor).item()),
                        "max_abs": float(tensor.abs().max().item()),
                        "nonzero": bool(torch.count_nonzero(tensor).item()),
                    }
                )

    nonzero_layers = sorted(
        item["layer"] for item in pseudo_query if item["nonzero"] and item["layer"] is not None
    )
    zero_layers = sorted(
        item["layer"] for item in pseudo_query if not item["nonzero"] and item["layer"] is not None
    )

    return {
        "architecture": config.get("architectures", []),
        "model_type": config.get("model_type"),
        "text_model_type": text_config.get("model_type"),
        "num_hidden_layers": num_layers,
        "attn_res_n_blocks": n_blocks,
        "block_size": block_size,
        "total_safetensor_keys": all_keys,
        "pseudo_query_key_count": len(pseudo_query),
        "nonzero_pseudo_query_count": sum(item["nonzero"] for item in pseudo_query),
        "nonzero_layers": nonzero_layers,
        "zero_layers": zero_layers,
        "pseudo_query": pseudo_query,
    }


def format_chat_prompt(tokenizer, user_prompt: str) -> str:
    if hasattr(tokenizer, "apply_chat_template"):
        try:
            return tokenizer.apply_chat_template(
                [{"role": "user", "content": user_prompt}],
                tokenize=False,
                add_generation_prompt=True,
            )
        except Exception:
            pass
    return (
        "<|im_start|>user\n"
        f"{user_prompt}<|im_end|>\n"
        "<|im_start|>assistant\n"
        "<think>\n\n</think>\n\n"
    )


def prepare_runtime_probe():
    from qwen3_5_attn_res.common.operator import AttnResOperator

    original_forward = AttnResOperator.forward
    calls: list[dict[str, Any]] = []

    def probed_forward(self, sources: torch.Tensor):
        name = getattr(self, "_probe_name", "<unnamed>")
        calls.append(
            {
                "name": name,
                "shape": list(sources.shape),
                "n_src": int(sources.shape[0]),
                "dtype": str(sources.dtype),
                "device": str(sources.device),
            }
        )
        return original_forward(self, sources)

    AttnResOperator.forward = probed_forward
    return AttnResOperator, original_forward, calls


def restore_runtime_probe(cls, original_forward) -> None:
    cls.forward = original_forward


def assign_probe_names(model) -> int:
    from qwen3_5_attn_res.common.operator import AttnResOperator

    count = 0
    for name, module in model.named_modules():
        if isinstance(module, AttnResOperator):
            module._probe_name = name
            count += 1
    return count


def pseudo_query_parameters(model) -> list[tuple[str, torch.nn.Parameter]]:
    return [
        (name, param)
        for name, param in model.named_parameters()
        if "attn_res" in name and "pseudo_query" in name
    ]


def run_forward_logits(model, inputs: dict[str, torch.Tensor]) -> torch.Tensor:
    with torch.no_grad():
        outputs = model(**inputs, use_cache=False)
    return outputs.logits.detach().float().cpu()


def top_tokens(tokenizer, logits: torch.Tensor, k: int = 5) -> list[dict[str, Any]]:
    values, indices = torch.topk(logits, k=k)
    result = []
    for value, index in zip(values.tolist(), indices.tolist()):
        result.append(
            {
                "token_id": int(index),
                "token": tokenizer.decode([int(index)]),
                "logit": float(value),
            }
        )
    return result


def summarize_calls(calls: list[dict[str, Any]]) -> dict[str, Any]:
    by_n_src = Counter(call["n_src"] for call in calls)
    by_module: dict[str, dict[str, Any]] = {}
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for call in calls:
        grouped[call["name"]].append(call)
    for name, items in grouped.items():
        by_module[name] = {
            "call_count": len(items),
            "n_src_values": sorted({item["n_src"] for item in items}),
            "shapes": [item["shape"] for item in items[:3]],
        }
    return {
        "total_calls": len(calls),
        "calls_by_n_src": {str(k): v for k, v in sorted(by_n_src.items())},
        "unique_modules_called": len(by_module),
        "modules": by_module,
        "first_calls": calls[:10],
    }


def validate_runtime_and_ablation(
    model_path: Path,
    user_prompt: str,
    dtype: torch.dtype,
    device_map: str,
) -> dict[str, Any]:
    from qwen3_5_attn_res.transformers.registration import (
        register_attn_res_auto_models,
    )
    from transformers import AutoModelForImageTextToText, AutoTokenizer

    register_attn_res_auto_models()
    probe_cls, original_forward, calls = prepare_runtime_probe()
    try:
        tokenizer = AutoTokenizer.from_pretrained(
            model_path,
            trust_remote_code=True,
        )
        model = AutoModelForImageTextToText.from_pretrained(
            model_path,
            dtype=dtype,
            device_map=device_map,
            trust_remote_code=True,
        )
        model.eval()
        operator_count = assign_probe_names(model)

        prompt = format_chat_prompt(tokenizer, user_prompt)
        inputs = tokenizer(prompt, return_tensors="pt")
        first_param = next(model.parameters())
        inputs = {k: v.to(first_param.device) for k, v in inputs.items()}

        normal_logits = run_forward_logits(model, inputs)
        runtime_summary = summarize_calls(calls)

        params = pseudo_query_parameters(model)
        backups = [(name, param.detach().clone()) for name, param in params]
        with torch.no_grad():
            for _, param in params:
                param.zero_()

        calls_before_zero = len(calls)
        zero_logits = run_forward_logits(model, inputs)
        zero_runtime_summary = summarize_calls(calls[calls_before_zero:])

        with torch.no_grad():
            for (_, param), (_, backup) in zip(params, backups):
                param.copy_(backup)

        diff = (normal_logits - zero_logits).abs()
        final_normal = normal_logits[0, -1]
        final_zero = zero_logits[0, -1]
        final_diff = (final_normal - final_zero).abs()

        return {
            "prompt": prompt,
            "input_token_count": int(inputs["input_ids"].shape[-1]),
            "operator_count_in_model": operator_count,
            "pseudo_query_param_count_in_model": len(params),
            "normal_runtime": runtime_summary,
            "zero_pseudo_runtime": zero_runtime_summary,
            "ablation": {
                "full_logits_max_abs_diff": float(diff.max().item()),
                "full_logits_mean_abs_diff": float(diff.mean().item()),
                "final_token_max_abs_diff": float(final_diff.max().item()),
                "final_token_mean_abs_diff": float(final_diff.mean().item()),
                "final_token_l2_diff": float(torch.linalg.vector_norm(final_normal - final_zero).item()),
                "normal_top1_token_id": int(torch.argmax(final_normal).item()),
                "zero_pseudo_top1_token_id": int(torch.argmax(final_zero).item()),
                "normal_next_token": tokenizer.decode([int(torch.argmax(final_normal).item())]),
                "zero_pseudo_next_token": tokenizer.decode([int(torch.argmax(final_zero).item())]),
                "normal_top5": top_tokens(tokenizer, final_normal, k=5),
                "zero_pseudo_top5": top_tokens(tokenizer, final_zero, k=5),
            },
        }
    finally:
        restore_runtime_probe(probe_cls, original_forward)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-path", required=True, type=Path)
    parser.add_argument("--prompt", default="你是谁？")
    parser.add_argument("--output-json", type=Path)
    parser.add_argument("--device-map", default="auto")
    parser.add_argument("--dtype", choices=["bfloat16", "float16", "float32"], default="bfloat16")
    args = parser.parse_args()

    dtype = {
        "bfloat16": torch.bfloat16,
        "float16": torch.float16,
        "float32": torch.float32,
    }[args.dtype]

    result = {
        "model_path": str(args.model_path),
        "weight_inspection": inspect_weights(args.model_path),
        "runtime_and_ablation": validate_runtime_and_ablation(
            args.model_path,
            user_prompt=args.prompt,
            dtype=dtype,
            device_map=args.device_map,
        ),
    }

    text = json.dumps(result, ensure_ascii=False, indent=2)
    if args.output_json:
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        args.output_json.write_text(text + "\n", encoding="utf-8")
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
