#!/usr/bin/env python3
"""Summarize Qwen3.5 4B/9B nested text-only AttnRes training outputs."""

from __future__ import annotations

import json
import math
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import torch
from safetensors import safe_open


ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "experiments" / "qwen35_4b9b_nested_text" / "manifest.json"
REPORT_PATH = ROOT / "reports" / "qwen35_4b9b_attnres_nested_text_training_report.md"
RESULTS_PATH = ROOT / "reports" / "qwen35_4b9b_attnres_nested_text_training_results.json"
PREVIOUS_2B_FULL = ROOT / "saves" / "qwen3_5-attn-res-2b" / "lora" / "self_cognition_attnres_pseudo_query"
PREVIOUS_2B_SWEEP = ROOT / "reports" / "qwen3_5_attnres_block_sweep_results.json"


def read_json(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def fmt(value: Any, digits: int = 4) -> str:
    if value is None:
        return "-"
    if isinstance(value, float):
        if math.isnan(value) or math.isinf(value):
            return "-"
        return f"{value:.{digits}f}"
    return str(value)


def layer_id_from_key(key: str) -> int | None:
    match = re.search(r"\.layers\.(\d+)\.", key)
    return int(match.group(1)) if match else None


def inspect_adapter(adapter_dir: Path) -> dict[str, Any]:
    path = adapter_dir / "adapter_model.safetensors"
    if not path.exists():
        return {"exists": False}

    pseudo = []
    total_keys = 0
    lora_keys = 0
    with safe_open(path, framework="pt", device="cpu") as handle:
        for key in handle.keys():
            total_keys += 1
            if "lora_" in key:
                lora_keys += 1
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
        "lora_key_count": lora_keys,
        "pseudo_query_key_count": len(pseudo),
        "nonzero_pseudo_query_count": sum(item["nonzero"] for item in pseudo),
        "nonzero_layers": nonzero_layers,
        "zero_layers": zero_layers,
        "pseudo_query_global_l2": float(sum(item["l2_norm"] ** 2 for item in pseudo) ** 0.5),
        "pseudo_query_max_abs": max((item["max_abs"] for item in pseudo), default=0.0),
    }


def expected_attnres_structure(num_layers: int, n_blocks: int) -> dict[str, Any]:
    block_size = num_layers // n_blocks
    if block_size * n_blocks != num_layers:
        n_blocks = num_layers
        block_size = 1

    no_call = []
    single_source = []
    multi_source = []
    completed_blocks = 0
    has_partial = False
    for layer in range(num_layers):
        n_src = completed_blocks + int(has_partial)
        if n_src == 0:
            no_call.append(layer)
        elif n_src == 1:
            single_source.append(layer)
        else:
            multi_source.append(layer)

        has_partial = True
        if (layer + 1) % block_size == 0:
            completed_blocks += 1
            has_partial = False

    return {
        "num_layers": num_layers,
        "attn_res_n_blocks": n_blocks,
        "block_size": block_size,
        "expected_no_call_layers": no_call,
        "expected_single_source_layers": single_source,
        "expected_multi_source_trainable_layers": multi_source,
    }


def collect_current_results() -> list[dict[str, Any]]:
    manifest = read_json(MANIFEST)
    results = []
    for model in manifest.get("models", []):
        output_dir = ROOT / model["output_dir"]
        train_results = read_json(output_dir / "train_results.json")
        eval_results = read_json(output_dir / "eval_results.json")
        adapter = inspect_adapter(output_dir)
        expected = expected_attnres_structure(model["num_hidden_layers"], model["attn_res_n_blocks"])
        results.append(
            {
                **model,
                "adapter_dir": str(output_dir),
                "train_results": train_results,
                "eval_results": eval_results,
                "adapter_inspection": adapter,
                "expected_structure": expected,
            }
        )
    return results


def collect_previous_results() -> list[dict[str, Any]]:
    previous = []
    full_train = read_json(PREVIOUS_2B_FULL / "train_results.json")
    previous.append(
        {
            "label": "2B full-dataset pseudo_query",
            "size": "2b",
            "attn_res_n_blocks": None,
            "adapter_dir": str(PREVIOUS_2B_FULL),
            "train_results": full_train,
            "eval_results": {},
            "adapter_inspection": inspect_adapter(PREVIOUS_2B_FULL),
            "note": "full dataset run; no validation split, eval_loss not comparable",
        }
    )

    sweep = read_json(PREVIOUS_2B_SWEEP)
    experiments = sweep.get("experiments", [])
    for n_blocks in (8, 24):
        match = next((item for item in experiments if item.get("attn_res_n_blocks") == n_blocks), None)
        if not match:
            continue
        previous.append(
            {
                "label": f"2B block sweep nblocks={n_blocks}",
                "size": "2b",
                "attn_res_n_blocks": n_blocks,
                "adapter_dir": match.get("adapter_dir"),
                "train_results": match.get("train_results", {}),
                "eval_results": match.get("eval_results", {}),
                "adapter_inspection": match.get("adapter_inspection", {}),
                "note": "90/10 split; directly comparable to the new 4B/9B configs",
            }
        )
    return previous


def markdown_table(rows: list[dict[str, Any]]) -> str:
    header = (
        "| run | train_loss | eval_loss | runtime_s | steps/s | pseudo_query nonzero layers | note |\n"
        "|---|---:|---:|---:|---:|---|---|"
    )
    lines = [header]
    for row in rows:
        train = row.get("train_results", {})
        eval_ = row.get("eval_results", {})
        adapter = row.get("adapter_inspection", {})
        nonzero_layers = adapter.get("nonzero_layers")
        if isinstance(nonzero_layers, list):
            layer_text = f"{len(nonzero_layers)} layers: {nonzero_layers[:4]}...{nonzero_layers[-4:]}" if len(nonzero_layers) > 8 else str(nonzero_layers)
        else:
            layer_text = "-"
        lines.append(
            "| {run} | {train_loss} | {eval_loss} | {runtime} | {steps} | {layers} | {note} |".format(
                run=row.get("label") or f"{row.get('size')} nested text",
                train_loss=fmt(train.get("train_loss")),
                eval_loss=fmt(eval_.get("eval_loss")),
                runtime=fmt(train.get("train_runtime"), 2),
                steps=fmt(train.get("train_steps_per_second"), 3),
                layers=layer_text,
                note=row.get("note", ""),
            )
        )
    return "\n".join(lines)


def write_report(current: list[dict[str, Any]], previous: list[dict[str, Any]]) -> None:
    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    finished = [item for item in current if item.get("train_results")]
    pending = [item for item in current if not item.get("train_results")]

    best_new = min(
        (item for item in current if item.get("eval_results", {}).get("eval_loss") is not None),
        key=lambda item: item["eval_results"]["eval_loss"],
        default=None,
    )
    best_2b = min(
        (item for item in previous if item.get("eval_results", {}).get("eval_loss") is not None),
        key=lambda item: item["eval_results"]["eval_loss"],
        default=None,
    )

    lines = [
        "# Qwen3.5 4B/9B AttnRes Nested Text Training Report",
        "",
        f"- Generated: {datetime.now(timezone.utc).isoformat(timespec='seconds')}",
        "- Dataset: `/data/cyx/dataset/self-cognition/questions2_merged_random_system.jsonl`",
        "- Method: LLaMA-Factory SFT, LoRA rank 8 on all linear targets, `additional_target: attn_res` to train/save AttnRes `pseudo_query` tensors.",
        "- Model variant: nested text-only `Qwen3_5AttnResNestedForCausalLM`, `attn_res_n_blocks=8`.",
        "- Comparison note: the old 2B full-dataset run has no validation split; the 2B block-sweep rows used the same 90/10 split style as this run.",
        "",
        "## Metrics",
        "",
        markdown_table(previous + current),
        "",
        "## AttnRes Parameter Check",
        "",
    ]

    for item in current:
        adapter = item.get("adapter_inspection", {})
        expected = item.get("expected_structure", {})
        lines.extend(
            [
                f"### {item.get('size')} nested text",
                "",
                f"- Adapter: `{item.get('adapter_dir')}`",
                f"- Expected zero/no-gradient layers: no-call `{expected.get('expected_no_call_layers')}`, single-source `{expected.get('expected_single_source_layers')}`.",
                f"- Expected multi-source pseudo-query trainable layers: `{expected.get('expected_multi_source_trainable_layers')}`.",
                f"- Saved pseudo_query tensors: {adapter.get('pseudo_query_key_count', '-')}; nonzero tensors: {adapter.get('nonzero_pseudo_query_count', '-')}; global L2: {fmt(adapter.get('pseudo_query_global_l2'), 6)}.",
                f"- Observed nonzero layers: `{adapter.get('nonzero_layers', '-')}`.",
                "",
            ]
        )

    lines.append("## Conclusion")
    lines.append("")
    if best_new and best_2b:
        delta = best_new["eval_results"]["eval_loss"] - best_2b["eval_results"]["eval_loss"]
        direction = "lower" if delta < 0 else "higher"
        lines.append(
            f"- Best new eval_loss is `{fmt(best_new['eval_results']['eval_loss'])}` from `{best_new.get('size')}`; "
            f"best comparable 2B eval_loss is `{fmt(best_2b['eval_results']['eval_loss'])}` from `{best_2b.get('label')}`. "
            f"The new best is `{fmt(abs(delta))}` {direction}."
        )
    elif pending:
        lines.append("- Training is not complete for all new models yet; rerun this script after tmux finishes to refresh the comparison.")
    else:
        lines.append("- No comparable eval_loss was found.")

    if finished:
        lines.append("- AttnRes participation is judged by saved nonzero `pseudo_query` tensors on multi-source layers plus LoRA adapter metrics; this report intentionally does not require merged models.")

    REPORT_PATH.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    current = collect_current_results()
    previous = collect_previous_results()
    write_json = {
        "current": current,
        "previous_2b": previous,
        "report_path": str(REPORT_PATH),
    }
    RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    RESULTS_PATH.write_text(json.dumps(write_json, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    write_report(current, previous)
    print(REPORT_PATH)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
