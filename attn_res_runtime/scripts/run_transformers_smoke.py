#!/usr/bin/env python3
"""Run a Transformers AttnRes smoke test."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-path", required=True)
    parser.add_argument("--architecture", required=True)
    args = parser.parse_args()

    from qwen3_5_attn_res.transformers.registration import (
        register_attn_res_auto_models,
    )
    from transformers import AutoModelForCausalLM, AutoTokenizer

    register_attn_res_auto_models()

    cfg_path = Path(args.model_path) / "config.json"
    original = json.loads(cfg_path.read_text(encoding="utf-8"))
    modified = dict(original)
    modified["architectures"] = [args.architecture]
    cfg_path.write_text(json.dumps(modified, indent=2), encoding="utf-8")
    try:
        model = AutoModelForCausalLM.from_pretrained(
            args.model_path,
            dtype=torch.bfloat16,
            trust_remote_code=True,
            device_map="auto",
        )
        tokenizer = AutoTokenizer.from_pretrained(args.model_path, trust_remote_code=True)
        inputs = tokenizer("Hello", return_tensors="pt").to(model.device)
        with torch.no_grad():
            outputs = model(**inputs)
        print(f"ok logits_shape={tuple(outputs.logits.shape)}")
    finally:
        cfg_path.write_text(json.dumps(original, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
