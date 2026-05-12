#!/usr/bin/env python3
"""Summarize and probe Qwen3.5-AttnRes block-count sweep outputs."""

from __future__ import annotations

import argparse
import gc
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import torch
from safetensors import safe_open

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, "/data/ly/codex/qwen3_5-attn-res/src")


def read_json(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def layer_id_from_key(key: str) -> int | None:
    match = re.search(r"\.layers\.(\d+)\.", key)
    return int(match.group(1)) if match else None


def inspect_adapter(adapter_dir: Path) -> dict[str, Any]:
    path = adapter_dir / "adapter_model.safetensors"
    if not path.exists():
        return {"exists": False}

    pseudo = []
    total_keys = 0
    with safe_open(path, framework="pt", device="cpu") as handle:
        for key in handle.keys():
            total_keys += 1
            if "attn_res" not in key or "pseudo_query" not in key:
                continue
            tensor = handle.get_tensor(key).float()
            pseudo.append(
                {
                    "key": key,
                    "layer": layer_id_from_key(key),
                    "l2_norm": float(torch.linalg.vector_norm(tensor).item()),
                    "max_abs": float(tensor.abs().max().item()),
                    "nonzero": bool(torch.count_nonzero(tensor).item()),
                }
            )

    nonzero_layers = sorted(
        item["layer"] for item in pseudo if item["nonzero"] and item["layer"] is not None
    )
    zero_layers = sorted(
        item["layer"] for item in pseudo if not item["nonzero"] and item["layer"] is not None
    )
    return {
        "exists": True,
        "total_adapter_keys": total_keys,
        "pseudo_query_key_count": len(pseudo),
        "nonzero_pseudo_query_count": sum(item["nonzero"] for item in pseudo),
        "nonzero_layers": nonzero_layers,
        "zero_layers": zero_layers,
        "pseudo_query_global_l2": float(
            sum(item["l2_norm"] ** 2 for item in pseudo) ** 0.5
        ),
        "pseudo_query_max_abs": max((item["max_abs"] for item in pseudo), default=0.0),
        "pseudo_query": pseudo,
    }


def expected_source_distribution(num_layers: int, n_blocks: int) -> dict[str, Any]:
    block_size = num_layers // n_blocks
    if block_size * n_blocks != num_layers:
        n_blocks = num_layers
        block_size = 1
    counts = Counter()
    effective_layers = []
    single_source_layers = []
    no_call_layers = [0]
    for layer in range(1, num_layers):
        n_src = ((layer - 1) // block_size) + 1
        n_src = min(n_src, n_blocks)
        counts[n_src] += 1
        if n_src >= 2:
            effective_layers.append(layer)
        else:
            single_source_layers.append(layer)
    return {
        "num_layers": num_layers,
        "attn_res_n_blocks": n_blocks,
        "block_size": block_size,
        "expected_call_count": num_layers - 1,
        "expected_calls_by_n_src": {str(k): v for k, v in sorted(counts.items())},
        "expected_no_call_layers": no_call_layers,
        "expected_single_source_layers": single_source_layers,
        "expected_pseudo_effective_layers": effective_layers,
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
        "<|im_start|>assistant\n<think>\n\n</think>\n\n"
    )


def prepare_runtime_probe():
    from qwen3_5_attn_res.common.operator import AttnResOperator

    original_forward = AttnResOperator.forward
    calls: list[dict[str, Any]] = []

    def probed_forward(self, sources: torch.Tensor):
        calls.append(
            {
                "name": getattr(self, "_probe_name", None),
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


def summarize_calls(calls: list[dict[str, Any]]) -> dict[str, Any]:
    by_n_src = Counter(item["n_src"] for item in calls)
    modules = defaultdict(int)
    for item in calls:
        modules[item["name"]] += 1
    return {
        "total_calls": len(calls),
        "calls_by_n_src": {str(k): v for k, v in sorted(by_n_src.items())},
        "unique_modules_called": len(modules),
        "first_calls": calls[:10],
    }


def top_tokens(tokenizer, logits: torch.Tensor, k: int = 5) -> list[dict[str, Any]]:
    values, indices = torch.topk(logits, k=k)
    return [
        {
            "token_id": int(index),
            "token": tokenizer.decode([int(index)]),
            "logit": float(value),
        }
        for value, index in zip(values.tolist(), indices.tolist())
    ]


def load_model(model_dir: Path, adapter_dir: Path, dtype: torch.dtype, device_map: str):
    from peft import PeftModel
    from qwen3_5_attn_res.transformers.registration import register_attn_res_auto_models
    from transformers import AutoModelForImageTextToText, AutoTokenizer

    register_attn_res_auto_models()
    tokenizer = AutoTokenizer.from_pretrained(model_dir, trust_remote_code=True)
    try:
        model = AutoModelForImageTextToText.from_pretrained(
            model_dir,
            dtype=dtype,
            device_map=device_map,
            trust_remote_code=True,
        )
    except TypeError:
        model = AutoModelForImageTextToText.from_pretrained(
            model_dir,
            torch_dtype=dtype,
            device_map=device_map,
            trust_remote_code=True,
        )
    model = PeftModel.from_pretrained(model, adapter_dir, is_trainable=False)
    model.eval()
    model.config.use_cache = False
    return tokenizer, model


def run_logits(model, inputs: dict[str, torch.Tensor]) -> torch.Tensor:
    with torch.no_grad():
        outputs = model(**inputs, use_cache=False)
    return outputs.logits.detach().float().cpu()


def zero_pseudo_query(model):
    params = [
        (name, param)
        for name, param in model.named_parameters()
        if "attn_res" in name and "pseudo_query" in name
    ]
    backups = [(name, param.detach().clone()) for name, param in params]
    with torch.no_grad():
        for _, param in params:
            param.zero_()
    return params, backups


def restore_params(params, backups) -> None:
    with torch.no_grad():
        for (_, param), (_, backup) in zip(params, backups):
            param.copy_(backup)


def probe_model(
    model_dir: Path,
    adapter_dir: Path,
    prompt_text: str,
    generation_prompts: list[str],
    max_new_tokens: int,
    dtype: torch.dtype,
    device_map: str,
) -> dict[str, Any]:
    probe_cls, original_forward, calls = prepare_runtime_probe()
    try:
        tokenizer, model = load_model(model_dir, adapter_dir, dtype=dtype, device_map=device_map)
        operator_count = assign_probe_names(model)
        first_param = next(model.parameters())

        prompt = format_chat_prompt(tokenizer, prompt_text)
        inputs = tokenizer(prompt, return_tensors="pt")
        inputs = {key: value.to(first_param.device) for key, value in inputs.items()}

        normal_logits = run_logits(model, inputs)
        normal_calls = summarize_calls(calls)

        params, backups = zero_pseudo_query(model)
        calls_before_zero = len(calls)
        zero_logits = run_logits(model, inputs)
        zero_calls = summarize_calls(calls[calls_before_zero:])
        restore_params(params, backups)

        diff = (normal_logits - zero_logits).abs()
        final_normal = normal_logits[0, -1]
        final_zero = zero_logits[0, -1]
        final_diff = (final_normal - final_zero).abs()

        generations = []
        for user_prompt in generation_prompts:
            chat_prompt = format_chat_prompt(tokenizer, user_prompt)
            gen_inputs = tokenizer(chat_prompt, return_tensors="pt")
            gen_inputs = {key: value.to(first_param.device) for key, value in gen_inputs.items()}
            input_len = int(gen_inputs["input_ids"].shape[-1])
            with torch.no_grad():
                generated = model.generate(
                    **gen_inputs,
                    max_new_tokens=max_new_tokens,
                    do_sample=False,
                    use_cache=False,
                    pad_token_id=tokenizer.pad_token_id,
                    eos_token_id=tokenizer.eos_token_id,
                )
            generations.append(
                {
                    "prompt": user_prompt,
                    "text": tokenizer.decode(
                        generated[0, input_len:],
                        skip_special_tokens=True,
                    ),
                }
            )

        result = {
            "operator_count_in_model": operator_count,
            "pseudo_query_param_count_in_model": len(params),
            "prompt": prompt,
            "input_token_count": int(inputs["input_ids"].shape[-1]),
            "normal_runtime": normal_calls,
            "zero_pseudo_runtime": zero_calls,
            "ablation": {
                "full_logits_max_abs_diff": float(diff.max().item()),
                "full_logits_mean_abs_diff": float(diff.mean().item()),
                "final_token_max_abs_diff": float(final_diff.max().item()),
                "final_token_mean_abs_diff": float(final_diff.mean().item()),
                "final_token_l2_diff": float(torch.linalg.vector_norm(final_normal - final_zero).item()),
                "normal_next_token": tokenizer.decode([int(torch.argmax(final_normal).item())]),
                "zero_pseudo_next_token": tokenizer.decode([int(torch.argmax(final_zero).item())]),
                "normal_top5": top_tokens(tokenizer, final_normal),
                "zero_pseudo_top5": top_tokens(tokenizer, final_zero),
            },
            "generations": generations,
        }
        del model
        del tokenizer
        gc.collect()
        torch.cuda.empty_cache()
        return result
    finally:
        restore_runtime_probe(probe_cls, original_forward)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--root",
        type=Path,
        default=Path("/data/ly/codex/LLaMA-Factory-attnres"),
    )
    parser.add_argument("--blocks", type=int, nargs="+", default=[1, 8, 12, 24])
    parser.add_argument("--prompt", default="你是谁？")
    parser.add_argument(
        "--generation-prompts",
        nargs="+",
        default=["你是谁？", "Who created you?", "你能做什么？"],
    )
    parser.add_argument("--max-new-tokens", type=int, default=32)
    parser.add_argument("--device-map", default="cuda:0")
    parser.add_argument("--dtype", default="bfloat16")
    parser.add_argument(
        "--output-json",
        type=Path,
        default=Path("/data/ly/codex/LLaMA-Factory-attnres/reports/qwen3_5_attnres_block_sweep_results.json"),
    )
    parser.add_argument("--skip-runtime-probe", action="store_true")
    args = parser.parse_args()

    dtype = {
        "bfloat16": torch.bfloat16,
        "float16": torch.float16,
        "float32": torch.float32,
    }[args.dtype]

    results = {
        "blocks": args.blocks,
        "prompt": args.prompt,
        "generation_prompts": args.generation_prompts,
        "experiments": [],
    }
    for n_blocks in args.blocks:
        model_dir = args.root / "experiments" / "attnres_block_sweep" / "base_models" / f"nblocks_{n_blocks}"
        adapter_dir = args.root / "saves" / "qwen3_5-attn-res-2b" / "block_sweep" / "lora" / f"nblocks_{n_blocks}"
        config = read_json(model_dir / "config.json")
        text_config = config.get("text_config", config)
        num_layers = int(text_config.get("num_hidden_layers", 24))
        item = {
            "attn_res_n_blocks": n_blocks,
            "model_dir": str(model_dir),
            "adapter_dir": str(adapter_dir),
            "expected_structure": expected_source_distribution(num_layers, n_blocks),
            "train_results": read_json(adapter_dir / "train_results.json"),
            "eval_results": read_json(adapter_dir / "eval_results.json"),
            "all_results": read_json(adapter_dir / "all_results.json"),
            "trainer_state": {
                key: read_json(adapter_dir / "trainer_state.json").get(key)
                for key in ["global_step", "train_batch_size", "num_train_epochs"]
            },
            "adapter_inspection": inspect_adapter(adapter_dir),
        }
        if not args.skip_runtime_probe and (adapter_dir / "adapter_model.safetensors").exists():
            item["runtime_probe"] = probe_model(
                model_dir=model_dir,
                adapter_dir=adapter_dir,
                prompt_text=args.prompt,
                generation_prompts=args.generation_prompts,
                max_new_tokens=args.max_new_tokens,
                dtype=dtype,
                device_map=args.device_map,
            )
        results["experiments"].append(item)
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        args.output_json.write_text(
            json.dumps(results, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )

    print(json.dumps(results, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
