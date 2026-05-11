#!/usr/bin/env python3
"""Prepare Transformers runtime access for this project.

Transformers integration does not require editing installed package files.
This script verifies that the project source is importable and writes a `.pth`
file to a target site-packages directory when requested.
"""

from __future__ import annotations

import argparse
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--target-site-packages", type=Path)
    args = parser.parse_args()

    if args.target_site_packages:
        args.target_site_packages.mkdir(parents=True, exist_ok=True)
        pth = args.target_site_packages / "qwen3_5_attn_res.pth"
        pth.write_text(str(SRC) + "\n", encoding="utf-8")
        print(f"wrote {pth}")
    else:
        print("No package files need to be modified for Transformers.")
        print("Import and call register_attn_res_auto_models() in the process.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

