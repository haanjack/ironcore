# Copyright (c) 2025-2026 Jaegeun Han
# SPDX-License-Identifier: Apache-2.0
"""Launch pretraining or SFT through IronCore's standard trainer selection.

python examples/train.py --config configs/example.yaml
 torchrun --standalone --nproc_per_node=2 examples/train.py --config configs/example.yaml

The data.task_type field selects pretrain or sft and its objective.
"""

from __future__ import annotations

import argparse

from ironcore.train import load_full_config, train


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    args = parser.parse_args()
    config = load_full_config(args.config)
    if config.data.task_type not in {"pretrain", "sft"}:
        parser.error("This example requires data.task_type=pretrain or sft")
    train(config)


if __name__ == "__main__":
    main()
