# Copyright (c) 2025-2026 Jaegeun Han
# SPDX-License-Identifier: Apache-2.0
"""Launch GRPO, including paged rollout, through the standard training API.

python examples/train_grpo.py --config path/to/single_gpu_grpo.yaml
"""

from __future__ import annotations

import argparse

from ironcore.train import load_full_config, train


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    args = parser.parse_args()
    config = load_full_config(args.config)
    if config.data.task_type != "grpo":
        parser.error("This example requires data.task_type=grpo")
    train(config)


if __name__ == "__main__":
    main()
