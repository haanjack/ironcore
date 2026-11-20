#!/usr/bin/env python3
# Copyright (c) 2025-2026 Jaegeun Han
# SPDX-License-Identifier: Apache-2.0
"""Generate from native or HF weights through IronCore's single-rank API.

python examples/generate_text.py --config configs/example.yaml --checkpoint models/run --prompt "Hello"
"""

from __future__ import annotations

import argparse

from ironcore.generate import generate
from ironcore.train import load_full_config


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--checkpoint")
    parser.add_argument("--prompt", default="Once upon a time")
    parser.add_argument(
        "--max-length", "--max-new-tokens", dest="max_new_tokens", type=int, default=200
    )
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--top-k", type=int, default=40)
    parser.add_argument("--no-sample", action="store_true")
    args = parser.parse_args()
    config = load_full_config(args.config)
    config.model.kv_cache.enabled = True
    print(
        generate(
            config,
            args.prompt,
            checkpoint=args.checkpoint,
            max_new_tokens=args.max_new_tokens,
            temperature=args.temperature,
            top_k=args.top_k,
            do_sample=not args.no_sample,
        )
    )


if __name__ == "__main__":
    main()
