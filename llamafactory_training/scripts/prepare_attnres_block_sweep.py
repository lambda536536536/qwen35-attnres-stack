#!/usr/bin/env python3
"""Prepare Qwen3.5-AttnRes block-count sweep assets."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path


DEFAULT_BLOCKS = (1, 8, 12, 24)


def write_json(path: Path, data: dict) -> None:
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def make_variant_model(source: Path, target: Path, n_blocks: int) -> None:
    target.mkdir(parents=True, exist_ok=True)
    for item in source.iterdir():
        dest = target / item.name
        if dest.exists() or dest.is_symlink():
            continue
        if item.name == "config.json":
            continue
        os.symlink(item, dest)

    config = json.loads((source / "config.json").read_text(encoding="utf-8"))
    config["attn_res_n_blocks"] = n_blocks
    text_config = config.setdefault("text_config", {})
    text_config["attn_res_n_blocks"] = n_blocks
    write_json(target / "config.json", config)


def make_train_yaml(path: Path, model_path: Path, output_dir: str, n_blocks: int) -> None:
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
report_to: none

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


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source-model", type=Path, default=Path("/data/cyx/weights/Qwen3.5-2B-AttnRes"))
    parser.add_argument(
        "--variant-root",
        type=Path,
        default=Path("/data/ly/codex/LLaMA-Factory-attnres/experiments/attnres_block_sweep/base_models"),
    )
    parser.add_argument(
        "--yaml-root",
        type=Path,
        default=Path("/data/ly/codex/LLaMA-Factory-attnres/examples/train_lora/attnres_block_sweep"),
    )
    parser.add_argument(
        "--output-prefix",
        default="saves/qwen3_5-attn-res-2b/block_sweep/lora",
    )
    parser.add_argument("--blocks", type=int, nargs="+", default=list(DEFAULT_BLOCKS))
    args = parser.parse_args()

    manifest = []
    for n_blocks in args.blocks:
        model_dir = args.variant_root / f"nblocks_{n_blocks}"
        yaml_path = args.yaml_root / f"kunlun_self_cognition_attnres_nblocks_{n_blocks}.yaml"
        output_dir = f"{args.output_prefix}/nblocks_{n_blocks}"
        make_variant_model(args.source_model, model_dir, n_blocks)
        make_train_yaml(yaml_path, model_dir, output_dir, n_blocks)
        manifest.append(
            {
                "attn_res_n_blocks": n_blocks,
                "model_dir": str(model_dir),
                "train_yaml": str(yaml_path),
                "output_dir": output_dir,
            }
        )

    manifest_path = args.variant_root.parent / "manifest.json"
    write_json(manifest_path, {"variants": manifest})
    print(manifest_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
