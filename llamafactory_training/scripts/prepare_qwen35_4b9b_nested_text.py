#!/usr/bin/env python3
"""Prepare Qwen3.5 4B/9B nested text-only AttnRes training assets."""

from __future__ import annotations

import argparse
import json
import os
import shutil
from collections import defaultdict
from pathlib import Path
from typing import Any

from safetensors import safe_open
from safetensors.torch import save_file


ROOT = Path(__file__).resolve().parents[1]
DATASET_SOURCE = Path("/data/cyx/dataset/self-cognition/questions2_merged_random_system.jsonl")
DATASET_LINK = ROOT / "data" / "kunlun_self_cognition.jsonl"
EXPERIMENT_ROOT = ROOT / "experiments" / "qwen35_4b9b_nested_text"
BASE_MODEL_ROOT = EXPERIMENT_ROOT / "base_models"
YAML_ROOT = ROOT / "examples" / "train_lora" / "qwen35_4b9b_nested_text"

MODEL_SPECS = {
    "4b": {
        "source": Path("/data/ly/weights/Qwen/Qwen3___5-4B"),
        "target_name": "qwen3_5_4b_attnres_nested_text",
        "output_dir": "saves/qwen3_5-attn-res-4b/lora/nested_text_self_cognition",
        "run_name": "qwen35-attnres-nested-text-4b-self-cognition",
    },
    "9b": {
        "source": Path("/data/ly/weights/Qwen/Qwen3___5-9B"),
        "target_name": "qwen3_5_9b_attnres_nested_text",
        "output_dir": "saves/qwen3_5-attn-res-9b/lora/nested_text_self_cognition",
        "run_name": "qwen35-attnres-nested-text-9b-self-cognition",
    },
}

TOKENIZER_FILES = (
    "LICENSE",
    "README.md",
    "chat_template.jinja",
    "configuration.json",
    "merges.txt",
    "tokenizer.json",
    "tokenizer_config.json",
    "vocab.json",
)

LANGUAGE_PREFIX = "model.language_model."


def write_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def ensure_symlink(source: Path, target: Path) -> None:
    if target.is_symlink() and Path(os.readlink(target)) == source:
        return
    if target.exists() or target.is_symlink():
        target.unlink()
    os.symlink(source, target)


def prepare_dataset_link() -> None:
    if not DATASET_SOURCE.exists():
        raise FileNotFoundError(f"dataset not found: {DATASET_SOURCE}")
    ensure_symlink(DATASET_SOURCE, DATASET_LINK)


def link_tokenizer_files(source: Path, target: Path) -> None:
    target.mkdir(parents=True, exist_ok=True)
    for name in TOKENIZER_FILES:
        src = source / name
        if not src.exists():
            continue
        dst = target / name
        if dst.exists() or dst.is_symlink():
            continue
        os.symlink(src, dst)


def build_text_config(source: Path, target: Path, n_blocks: int) -> dict[str, Any]:
    source_config = json.loads((source / "config.json").read_text(encoding="utf-8"))
    if "text_config" not in source_config:
        raise ValueError(f"{source} is expected to contain a nested text_config")

    text_config = dict(source_config["text_config"])
    text_config["architectures"] = ["Qwen3_5AttnResNestedForCausalLM"]
    text_config["model_type"] = text_config.get("model_type", "qwen3_5_text")
    text_config["attn_res_n_blocks"] = n_blocks

    if "tie_word_embeddings" not in text_config and "tie_word_embeddings" in source_config:
        text_config["tie_word_embeddings"] = source_config["tie_word_embeddings"]

    if "transformers_version" in source_config and "transformers_version" not in text_config:
        text_config["transformers_version"] = source_config["transformers_version"]

    write_json(target / "config.json", text_config)
    return text_config


def renamed_language_key(key: str) -> str | None:
    if key.startswith(LANGUAGE_PREFIX):
        return "model." + key[len(LANGUAGE_PREFIX) :]
    if key == "lm_head.weight":
        return key
    return None


def converted_weights_exist(target: Path) -> bool:
    index_path = target / "model.safetensors.index.json"
    if not index_path.exists():
        return False
    try:
        index = json.loads(index_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return False
    return all((target / file_name).exists() for file_name in set(index.get("weight_map", {}).values()))


def convert_text_weights(source: Path, target: Path, force: bool = False) -> dict[str, Any]:
    if converted_weights_exist(target) and not force:
        index = json.loads((target / "model.safetensors.index.json").read_text(encoding="utf-8"))
        return {
            "status": "skipped_existing",
            "weight_count": len(index.get("weight_map", {})),
            "total_size": int(index.get("metadata", {}).get("total_size", 0)),
            "shards": sorted(set(index.get("weight_map", {}).values())),
        }

    source_index_path = source / "model.safetensors.index.json"
    if not source_index_path.exists():
        raise FileNotFoundError(f"missing source index: {source_index_path}")

    source_index = json.loads(source_index_path.read_text(encoding="utf-8"))
    source_weight_map = source_index["weight_map"]
    keys_by_shard: dict[str, list[tuple[str, str]]] = defaultdict(list)
    for old_key, shard_name in source_weight_map.items():
        new_key = renamed_language_key(old_key)
        if new_key is not None:
            keys_by_shard[shard_name].append((old_key, new_key))

    if not keys_by_shard:
        raise ValueError(f"no text weights found under {LANGUAGE_PREFIX} in {source}")

    tmp_dir = target / ".weight_conversion_tmp"
    if tmp_dir.exists():
        shutil.rmtree(tmp_dir)
    tmp_dir.mkdir(parents=True)

    weight_map: dict[str, str] = {}
    total_size = 0
    shard_names = []
    try:
        for shard_name in sorted(keys_by_shard):
            source_shard = source / shard_name
            tensors = {}
            with safe_open(source_shard, framework="pt", device="cpu") as handle:
                for old_key, new_key in keys_by_shard[shard_name]:
                    tensor = handle.get_tensor(old_key)
                    tensors[new_key] = tensor
                    weight_map[new_key] = shard_name
                    total_size += tensor.numel() * tensor.element_size()

            if not tensors:
                continue

            save_file(tensors, str(tmp_dir / shard_name), metadata={"format": "pt"})
            shard_names.append(shard_name)

        if force:
            for path in target.glob("model*.safetensors"):
                path.unlink()

        for shard_name in shard_names:
            shutil.move(str(tmp_dir / shard_name), str(target / shard_name))

        index = {"metadata": {"total_size": total_size}, "weight_map": dict(sorted(weight_map.items()))}
        write_json(target / "model.safetensors.index.json", index)
    finally:
        if tmp_dir.exists():
            shutil.rmtree(tmp_dir)

    return {
        "status": "converted",
        "weight_count": len(weight_map),
        "total_size": total_size,
        "shards": shard_names,
    }


def make_train_yaml(path: Path, model_path: Path, output_dir: str, run_name: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    content = f"""### model
model_name_or_path: {model_path}
trust_remote_code: true
disable_gradient_checkpointing: true

### method
stage: sft
do_train: true
do_eval: true
finetuning_type: lora
lora_rank: 8
lora_target: all
additional_target: attn_res

### dataset
dataset: kunlun_self_cognition
template: qwen3
cutoff_len: 1024
max_samples: null
val_size: 0.1
overwrite_cache: true
preprocessing_num_workers: 8
dataloader_num_workers: 4

### output
output_dir: {output_dir}
logging_steps: 10
save_steps: 100
plot_loss: true
overwrite_output_dir: true
save_only_model: false
report_to: wandb
run_name: {run_name}

### train
per_device_train_batch_size: 1
gradient_accumulation_steps: 8
learning_rate: 1.0e-4
num_train_epochs: 1.0
lr_scheduler_type: cosine
warmup_ratio: 0.1
bf16: true
ddp_timeout: 180000000
seed: 42
data_seed: 42
eval_strategy: epoch
resume_from_checkpoint: null
"""
    path.write_text(content, encoding="utf-8")


def prepare_model(size: str, n_blocks: int, force: bool) -> dict[str, Any]:
    spec = MODEL_SPECS[size]
    source = spec["source"]
    target = BASE_MODEL_ROOT / spec["target_name"]
    if not source.exists():
        raise FileNotFoundError(f"source model not found: {source}")

    target.mkdir(parents=True, exist_ok=True)
    link_tokenizer_files(source, target)
    config = build_text_config(source, target, n_blocks)
    weights = convert_text_weights(source, target, force=force)

    yaml_path = YAML_ROOT / f"qwen35_{size}_attnres_nested_text_self_cognition.yaml"
    make_train_yaml(yaml_path, target, spec["output_dir"], spec["run_name"])

    return {
        "size": size,
        "source_model": str(source),
        "model_dir": str(target),
        "train_yaml": str(yaml_path),
        "output_dir": spec["output_dir"],
        "run_name": spec["run_name"],
        "attn_res_n_blocks": n_blocks,
        "num_hidden_layers": config["num_hidden_layers"],
        "hidden_size": config["hidden_size"],
        "num_attention_heads": config["num_attention_heads"],
        "num_key_value_heads": config["num_key_value_heads"],
        "tie_word_embeddings": config.get("tie_word_embeddings"),
        "weight_conversion": weights,
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--n-blocks", type=int, default=8)
    parser.add_argument("--models", nargs="+", default=["4b", "9b"], choices=sorted(MODEL_SPECS))
    parser.add_argument("--force", action="store_true", help="rewrite converted text-only safetensors")
    args = parser.parse_args()

    prepare_dataset_link()
    manifest = [prepare_model(size, args.n_blocks, force=args.force) for size in args.models]
    manifest_path = EXPERIMENT_ROOT / "manifest.json"
    write_json(
        manifest_path,
        {
            "dataset": str(DATASET_SOURCE),
            "dataset_link": str(DATASET_LINK),
            "attn_res_n_blocks": args.n_blocks,
            "models": manifest,
        },
    )
    print(manifest_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
