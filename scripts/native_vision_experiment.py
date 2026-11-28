# Copyright (c) 2025-2026 Jaegeun Han
#
# SPDX-License-Identifier: Apache-2.0

"""Prepare and score the native 16×16 image-grounding SFT experiment."""

import argparse
import hashlib
import json
import time
from collections import defaultdict
from copy import deepcopy
from pathlib import Path

import numpy as np

COLORS = ("red", "green", "blue", "yellow")
RGB = np.array([(255, 0, 0), (0, 255, 0), (0, 0, 255), (255, 255, 0)], dtype=np.uint8)
SHAPES = ("filled square", "corner", "diagonal")
MASKS = np.array([[[1, 1], [1, 1]], [[1, 1], [1, 0]], [[1, 0], [0, 1]]], dtype=np.uint8)


def render_split(count, validation, seed):
    rng = np.random.default_rng(seed)
    images = []
    swapped_images = []
    prompts = []
    responses = []
    swapped_responses = []
    groups = set()
    seen = set()
    while len(images) < count:
        cells = sorted(int(cell) for cell in rng.choice(64, 2, replace=False))
        shapes = [int(shape) for shape in rng.choice(3, 2, replace=False)]
        colors = [int(color) for color in rng.choice(4, 2, replace=False)]
        target = int(rng.integers(2))
        group = (*cells, *shapes)
        key = (*group, *colors, target)
        if (
            (cells[0] + 2 * cells[1] + shapes[0] + 3 * shapes[1]) % 5 == 0
        ) != validation or key in seen:
            continue
        seen.add(key)
        groups.add(group)
        image = np.zeros((3, 16, 16), dtype=np.uint8)
        for cell, shape, color in zip(cells, shapes, colors, strict=True):
            row, column = divmod(cell, 8)
            image[:, row * 2 : row * 2 + 2, column * 2 : column * 2 + 2] = (
                RGB[color, :, None, None] * MASKS[shape]
            )
        target_cell = cells[target]
        row, column = divmod(target_cell, 8)
        changed = image.copy()
        new_color = (colors[target] + 1) % len(COLORS)
        changed[:, row * 2 : row * 2 + 2, column * 2 : column * 2 + 2] = (
            RGB[new_color, :, None, None] * MASKS[shapes[target]]
        )
        images.append(image)
        swapped_images.append(changed)
        prompts.append(f"Give the color and cell number of the {SHAPES[shapes[target]]}.\nAnswer:")
        responses.append(f" {COLORS[colors[target]]} {target_cell}")
        swapped_responses.append(f" {COLORS[new_color]} {target_cell}")
    return (
        {
            "pixel_values": np.stack(images),
            "prompts": np.asarray(prompts),
            "responses": np.asarray(responses),
        },
        {
            "pixel_values": np.stack(swapped_images),
            "prompts": np.asarray(prompts),
            "responses": np.asarray(swapped_responses),
        },
        groups,
    )


def write_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    staged = path.with_suffix(path.suffix + ".tmp")
    staged.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    staged.replace(path)


def prepare(directory, manifest):
    directory.mkdir(parents=True, exist_ok=True)
    train, _, training_groups = render_split(1200, validation=False, seed=42)
    validation, counterfactual, validation_groups = render_split(320, validation=True, seed=17)
    assert not (training_groups & validation_groups)
    splits = {"train": train, "validation": validation, "counterfactual": counterfactual}
    summary = {}
    for name, data in splits.items():
        path = directory / f"{name}.npz"
        staged = path.with_name(f".{name}.npz")
        np.savez_compressed(staged, **data)
        staged.replace(path)
        summary[name] = {
            "examples": len(data["prompts"]),
            "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        }
    write_json(
        manifest,
        {
            "dataset": "native-vision-sft-v1",
            "image_shape": [3, 16, 16],
            "train_seed": 42,
            "validation_seed": 17,
            "overlapping_cell_shape_groups": 0,
            "splits": summary,
        },
    )


def score(config_path, output, batch_size):
    import torch

    from ironcore import get_tokenizer
    from ironcore._inference import inference_runtime, load_inference_model
    from ironcore.dataloader.vision_sft import VisionSFTDataset
    from ironcore.train import load_full_config

    # Greedy scoring loads a complete model on one rank, regardless of how it was trained.
    config = load_full_config(
        config_path,
        overrides={
            "trainer.micro_batch_size": batch_size,
            "trainer.train_batch_size": batch_size,
            "trainer.gradient_accumulation_steps": 1,
        },
    )
    root = Path(config.data.vision_sft_dir)
    vision = config.model.vision
    device_label = torch.cuda.get_device_name() if torch.cuda.is_available() else "CPU"

    with inference_runtime(config) as runtime, torch.inference_mode():
        tokenizer = get_tokenizer()
        validation = VisionSFTDataset(root / "validation.npz", vision, config.data.seq_length)
        changed = VisionSFTDataset(root / "counterfactual.npz", vision, config.data.seq_length)
        sample_text = validation.prompt_ids[0][vision.num_tokens :].unsqueeze(0)

        base = deepcopy(runtime)
        base.trainer.model_path = ""
        base.model.vision.enabled = False
        text_model, _ = load_inference_model(base)
        text_logits, _ = text_model(sample_text)
        text_logits = text_logits.cpu()
        del text_model
        base.model.vision.enabled = True
        initial, _ = load_inference_model(base)
        initial_logits, _ = initial(sample_text)
        text_error = (text_logits - initial_logits.cpu()).abs().max().item()
        del initial, initial_logits, text_logits

        model, step = load_inference_model(runtime)
        first_image = validation.pixels[:1]
        first_ids = validation.prompt_ids[0].unsqueeze(0)
        expected_logits, _ = model(first_ids, pixel_values=first_image)
        expected_logits = expected_logits.cpu()
        del model
        model, reloaded_step = load_inference_model(runtime)
        assert step == reloaded_step and step >= 0
        reloaded_logits, _ = model(first_ids, pixel_values=first_image)
        reload_error = (expected_logits - reloaded_logits.cpu()).abs().max().item()
        del expected_logits, reloaded_logits

        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
        print(f"Greedy scoring {len(validation)} original images", flush=True)
        original, original_exact = score_condition(
            model, validation, validation.pixels, tokenizer, batch_size
        )
        print(f"Greedy scoring {len(changed)} counterfactual images", flush=True)
        counterfactual, changed_exact = score_condition(
            model, changed, changed.pixels, tokenizer, batch_size
        )
        print(f"Greedy scoring {len(validation)} blank images", flush=True)
        blank, _ = score_condition(
            model, validation, torch.zeros_like(validation.pixels), tokenizer, batch_size
        )
        result = {
            "device": device_label,
            "precision": str(next(model.parameters()).dtype),
            "checkpoint_step": step,
            "visual_tokens": vision.num_tokens,
            "projector": vision.projector,
            "greedy_batch_size": batch_size,
            "validation_examples": len(validation),
            "text_only_initial_max_logit_error": text_error,
            "checkpoint_reload_max_logit_error": reload_error,
            "inference_peak_allocated_bytes": (
                torch.cuda.max_memory_allocated() if torch.cuda.is_available() else None
            ),
            "image": original,
            "counterfactual_image": counterfactual,
            "blank_image": blank,
            "correct_on_both_images": sum(
                x and y for x, y in zip(original_exact, changed_exact, strict=True)
            ),
        }
    write_json(output, result)
    print(json.dumps(result, indent=2))


def score_condition(model, dataset, pixels, tokenizer, batch_size):
    import torch

    groups = defaultdict(list)
    for index, prompt in enumerate(dataset.prompt_ids):
        groups[len(prompt)].append(index)
    predictions = [None] * len(dataset)
    latencies_ms = []
    max_tokens = max(map(len, dataset.response_ids)) + 1
    for indices in groups.values():
        for start in range(0, len(indices), batch_size):
            batch = indices[start : start + batch_size]
            input_ids = torch.stack([dataset.prompt_ids[index] for index in batch]).to(model.device)
            images = pixels[batch].to(model.device)
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            now = time.perf_counter()
            for _ in range(max_tokens):
                logits, _ = model(input_ids, pixel_values=images)
                chosen = logits[:, -1].argmax(dim=-1, keepdim=True)
                input_ids = torch.cat((input_ids, chosen), dim=1)
            generated = input_ids[:, -max_tokens:].tolist()
            latencies_ms.append((time.perf_counter() - now) * 1000)
            for index, ids in zip(batch, generated, strict=True):
                if tokenizer.eos_token_id in ids:
                    ids = ids[: ids.index(tokenizer.eos_token_id)]
                predictions[index] = tokenizer.decode(ids).strip().split()

    expected = [tokenizer.decode(ids).strip().split() for ids in dataset.response_ids]
    exact = [actual == target for actual, target in zip(predictions, expected, strict=True)]
    color = sum(
        actual[:1] == target[:1] for actual, target in zip(predictions, expected, strict=True)
    )
    cell = sum(
        actual[1:2] == target[1:2] for actual, target in zip(predictions, expected, strict=True)
    )
    return {
        "correct_color": color,
        "correct_cell": cell,
        "correct_joint": sum(exact),
        "p95_batch_latency_ms": float(np.percentile(latencies_ms, 95)),
    }, exact


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    create = commands.add_parser("prepare")
    create.add_argument("directory", type=Path)
    create.add_argument("manifest", type=Path)
    evaluate = commands.add_parser("score")
    evaluate.add_argument("config", type=Path)
    evaluate.add_argument("output", type=Path)
    evaluate.add_argument("--batch-size", type=int, default=16)
    args = parser.parse_args()
    if args.command == "prepare":
        prepare(args.directory, args.manifest)
    else:
        if args.batch_size < 1:
            parser.error("batch size must be positive")
        score(args.config, args.output, args.batch_size)


if __name__ == "__main__":
    main()
