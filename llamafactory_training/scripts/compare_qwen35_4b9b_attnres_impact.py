#!/usr/bin/env python3
"""Compare learned AttnRes impact between the 4B and 9B adapters."""

from __future__ import annotations

import gc
import json
import math
import os
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
from datasets import load_dataset
from peft import PeftModel
from safetensors import safe_open
from torch.nn import functional as F
from torch.utils.data import DataLoader
from transformers import AutoModelForCausalLM, AutoTokenizer


ROOT = Path(__file__).resolve().parents[1]
DATASET = Path("/data/cyx/dataset/self-cognition/questions2_merged_random_system.jsonl")
RUNTIME_SRC = Path("/data/ly/codex/qwen3_5-attn-res/src")
MANIFEST = ROOT / "experiments" / "qwen35_4b9b_nested_text" / "manifest.json"
REPORT = ROOT / "reports" / "qwen35_4b9b_attnres_impact_comparison.md"
RESULTS = ROOT / "reports" / "qwen35_4b9b_attnres_impact_comparison.json"


@dataclass(frozen=True)
class ModelSpec:
    size: str
    model_dir: Path
    adapter_dir: Path
    hidden_size: int


def read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def layer_id(key: str) -> int | None:
    marker = ".layers."
    if marker not in key:
        return None
    rest = key.split(marker, 1)[1]
    value = rest.split(".", 1)[0]
    return int(value) if value.isdigit() else None


def load_specs() -> list[ModelSpec]:
    manifest = read_json(MANIFEST)
    specs = []
    for item in manifest["models"]:
        specs.append(
            ModelSpec(
                size=item["size"],
                model_dir=Path(item["model_dir"]),
                adapter_dir=ROOT / item["output_dir"],
                hidden_size=int(item["hidden_size"]),
            )
        )
    return specs


def inspect_pseudo_query(spec: ModelSpec) -> dict[str, Any]:
    adapter_path = spec.adapter_dir / "adapter_model.safetensors"
    layers = []
    with safe_open(adapter_path, framework="pt", device="cpu") as handle:
        for key in handle.keys():
            if "attn_res" not in key or "pseudo_query" not in key:
                continue
            tensor = handle.get_tensor(key).float()
            norm = float(torch.linalg.vector_norm(tensor).item())
            layers.append(
                {
                    "layer": layer_id(key),
                    "l2": norm,
                    "rms": norm / math.sqrt(spec.hidden_size),
                    "max_abs": float(tensor.abs().max().item()),
                    "nonzero": bool(torch.count_nonzero(tensor).item()),
                }
            )

    nonzero = [item for item in layers if item["nonzero"]]
    global_l2 = float(sum(item["l2"] ** 2 for item in layers) ** 0.5)
    global_rms = global_l2 / math.sqrt(max(1, len(layers)) * spec.hidden_size)
    return {
        "pseudo_query_count": len(layers),
        "nonzero_count": len(nonzero),
        "nonzero_layers": [item["layer"] for item in nonzero],
        "global_l2": global_l2,
        "global_rms": global_rms,
        "mean_nonzero_layer_l2": sum(item["l2"] for item in nonzero) / max(1, len(nonzero)),
        "mean_nonzero_layer_rms": sum(item["rms"] for item in nonzero) / max(1, len(nonzero)),
        "max_layer_l2": max((item["l2"] for item in layers), default=0.0),
        "max_abs": max((item["max_abs"] for item in layers), default=0.0),
        "layers": sorted(layers, key=lambda item: -1 if item["layer"] is None else item["layer"]),
    }


def manual_chat_text(messages: list[dict[str, str]], include_assistant: bool) -> str:
    parts = []
    for message in messages:
        role = message["role"]
        content = message.get("content", "")
        if role == "assistant" and not include_assistant:
            parts.append("<|im_start|>assistant\n")
            break
        parts.append(f"<|im_start|>{role}\n{content}<|im_end|>\n")
    return "".join(parts)


def make_eval_dataset(tokenizer, max_length: int = 1024) -> list[dict[str, torch.Tensor]]:
    dataset = load_dataset("json", data_files=str(DATASET), split="train")
    validation = dataset.train_test_split(test_size=0.1, seed=42)["test"]
    records = []
    for row in validation:
        messages = row["messages"]
        if not messages or messages[-1]["role"] != "assistant":
            continue
        prompt_text = manual_chat_text(messages, include_assistant=False)
        full_text = manual_chat_text(messages, include_assistant=True)
        prompt_ids = tokenizer(prompt_text, add_special_tokens=False)["input_ids"]
        full_ids = tokenizer(full_text, add_special_tokens=False)["input_ids"][:max_length]
        if len(full_ids) <= 1:
            continue
        labels = list(full_ids)
        mask_len = min(len(prompt_ids), len(labels))
        labels[:mask_len] = [-100] * mask_len
        if all(value == -100 for value in labels):
            continue
        records.append(
            {
                "input_ids": torch.tensor(full_ids, dtype=torch.long),
                "labels": torch.tensor(labels, dtype=torch.long),
            }
        )
    return records


def collate(batch: list[dict[str, torch.Tensor]], pad_token_id: int) -> dict[str, torch.Tensor]:
    max_len = max(item["input_ids"].numel() for item in batch)
    input_ids = torch.full((len(batch), max_len), pad_token_id, dtype=torch.long)
    labels = torch.full((len(batch), max_len), -100, dtype=torch.long)
    attention_mask = torch.zeros((len(batch), max_len), dtype=torch.long)
    for idx, item in enumerate(batch):
        length = item["input_ids"].numel()
        input_ids[idx, :length] = item["input_ids"]
        labels[idx, :length] = item["labels"]
        attention_mask[idx, :length] = 1
    return {"input_ids": input_ids, "labels": labels, "attention_mask": attention_mask}


def compute_loss(model, dataloader, device: torch.device) -> dict[str, float]:
    total_loss = 0.0
    total_tokens = 0
    with torch.inference_mode():
        for batch in dataloader:
            input_ids = batch["input_ids"].to(device)
            labels = batch["labels"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            outputs = model(input_ids=input_ids, attention_mask=attention_mask, use_cache=False)
            logits = outputs.logits[:, :-1, :].float()
            shifted_labels = labels[:, 1:]
            loss = F.cross_entropy(
                logits.reshape(-1, logits.size(-1)),
                shifted_labels.reshape(-1),
                ignore_index=-100,
                reduction="sum",
            )
            valid = int((shifted_labels != -100).sum().item())
            total_loss += float(loss.item())
            total_tokens += valid
    return {"loss": total_loss / max(1, total_tokens), "tokens": total_tokens}


def zero_pseudo_query(model) -> list[tuple[torch.nn.Parameter, torch.Tensor]]:
    backups = []
    with torch.no_grad():
        for name, param in model.named_parameters():
            if "attn_res" in name and "pseudo_query" in name:
                backups.append((param, param.detach().clone()))
                param.zero_()
    return backups


def restore(backups: list[tuple[torch.nn.Parameter, torch.Tensor]]) -> None:
    with torch.no_grad():
        for param, value in backups:
            param.copy_(value)


def load_model(spec: ModelSpec):
    if str(RUNTIME_SRC) not in sys.path:
        sys.path.insert(0, str(RUNTIME_SRC))
    from qwen3_5_attn_res.transformers.registration import register_attn_res_auto_models

    register_attn_res_auto_models()
    tokenizer = AutoTokenizer.from_pretrained(spec.model_dir, trust_remote_code=True, padding_side="right")
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    kwargs = {
        "trust_remote_code": True,
        "device_map": {"": 0},
    }
    try:
        model = AutoModelForCausalLM.from_pretrained(spec.model_dir, dtype=torch.bfloat16, **kwargs)
    except TypeError:
        model = AutoModelForCausalLM.from_pretrained(spec.model_dir, torch_dtype=torch.bfloat16, **kwargs)

    model = PeftModel.from_pretrained(model, spec.adapter_dir, is_trainable=False)
    model.eval()
    model.config.use_cache = False
    return tokenizer, model


def evaluate_spec(spec: ModelSpec, batch_size: int) -> dict[str, Any]:
    pseudo = inspect_pseudo_query(spec)
    tokenizer, model = load_model(spec)
    device = next(model.parameters()).device
    eval_records = make_eval_dataset(tokenizer)
    dataloader = DataLoader(
        eval_records,
        batch_size=batch_size,
        shuffle=False,
        collate_fn=lambda batch: collate(batch, tokenizer.pad_token_id),
    )
    normal = compute_loss(model, dataloader, device)
    backups = zero_pseudo_query(model)
    zero = compute_loss(model, dataloader, device)
    restore(backups)

    del model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    delta = zero["loss"] - normal["loss"]
    return {
        "size": spec.size,
        "model_dir": str(spec.model_dir),
        "adapter_dir": str(spec.adapter_dir),
        "pseudo_query": pseudo,
        "direct_eval": {
            "records": len(eval_records),
            "normal_loss": normal["loss"],
            "zero_pseudo_query_loss": zero["loss"],
            "zero_minus_normal": delta,
            "relative_delta": delta / normal["loss"],
            "tokens": normal["tokens"],
        },
    }


def fmt(value: float, digits: int = 6) -> str:
    return f"{value:.{digits}f}"


def write_outputs(results: list[dict[str, Any]]) -> None:
    RESULTS.write_text(json.dumps({"results": results}, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    lines = [
        "# Qwen3.5 4B/9B AttnRes Impact Comparison",
        "",
        "This compares the learned AttnRes `pseudo_query` effect after training. The zero-pseudo ablation sets all `attn_res.pseudo_query` tensors to zero while keeping the same base model and LoRA adapter. In this implementation, zero query makes AttnRes reduce to the normal residual sum, so `zero_loss - normal_loss` estimates the learned AttnRes reweighting benefit.",
        "",
        "| model | global L2 | global RMS | mean nonzero layer RMS | normal loss | zero-pseudo loss | zero-normal delta | relative delta |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for item in results:
        pseudo = item["pseudo_query"]
        eval_ = item["direct_eval"]
        lines.append(
            "| {size} | {l2} | {grms} | {lrms} | {normal} | {zero} | {delta} | {relative} |".format(
                size=item["size"],
                l2=fmt(pseudo["global_l2"]),
                grms=fmt(pseudo["global_rms"], 8),
                lrms=fmt(pseudo["mean_nonzero_layer_rms"], 8),
                normal=fmt(eval_["normal_loss"]),
                zero=fmt(eval_["zero_pseudo_query_loss"]),
                delta=fmt(eval_["zero_minus_normal"], 8),
                relative=fmt(eval_["relative_delta"] * 100, 5) + "%",
            )
        )

    lines.extend(
        [
            "",
            "## Interpretation",
            "",
        ]
    )
    by_size = {item["size"]: item for item in results}
    if "4b" in by_size and "9b" in by_size:
        p4 = by_size["4b"]["pseudo_query"]
        p9 = by_size["9b"]["pseudo_query"]
        e4 = by_size["4b"]["direct_eval"]
        e9 = by_size["9b"]["direct_eval"]
        lines.append(
            f"- Raw global L2 is larger on 9B: `{fmt(p9['global_l2'])}` vs `{fmt(p4['global_l2'])}`, about `{fmt(p9['global_l2'] / p4['global_l2'], 3)}x`."
        )
        lines.append(
            f"- After normalizing by hidden size and layer count, global RMS is nearly the same: 9B `{fmt(p9['global_rms'], 8)}` vs 4B `{fmt(p4['global_rms'], 8)}`."
        )
        lines.append(
            f"- Zero-pseudo eval delta is 9B `{fmt(e9['zero_minus_normal'], 8)}` and 4B `{fmt(e4['zero_minus_normal'], 8)}`. Positive means learned AttnRes lowers loss; negative means the learned query hurts that direct loss metric."
        )
    REPORT.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    batch_size = int(os.environ.get("ATTNRES_IMPACT_BATCH_SIZE", "2"))
    results = [evaluate_spec(spec, batch_size=batch_size) for spec in load_specs()]
    write_outputs(results)
    print(REPORT)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
