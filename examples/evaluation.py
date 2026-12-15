# Copyright (c) 2025-2026 Jaegeun Han
# SPDX-License-Identifier: Apache-2.0
"""Evaluate a checkpoint using IronCore's supported evaluation entrypoint.

python examples/evaluation.py --config configs/example.yaml --checkpoint models/run --task hellaswag
"""

from __future__ import annotations

import argparse
import json

from ironcore.evaluate import evaluate


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--checkpoint")
    parser.add_argument("--task", required=True)
    parser.add_argument("--num-samples", type=int)
    parser.add_argument("--num-gpus", type=int, default=1)
    args = parser.parse_args()
    result = evaluate(
        args.config,
        task=args.task,
        checkpoint=args.checkpoint,
        num_samples=args.num_samples,
        num_gpus=args.num_gpus,
    )
    print(json.dumps(result, indent=2))
    if result["status"] != "ok":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
