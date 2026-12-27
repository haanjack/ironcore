"""Screen hybrid MLA schedules on synthetic local and long-range retrieval."""

from __future__ import annotations

import argparse
import json
import math
import random
from dataclasses import asdict
from pathlib import Path

import torch
import torch.nn.functional as F
from model import (
    MLA,
    WIDTH,
    Configuration,
    RetrievalModel,
    delta_parallel,
    delta_recurrent,
    keep_top,
    visibility,
)
from torch import Tensor

CONTEXT = 64
EVAL_CONTEXT = 128
BATCH = 16
BUDGET_RATIO = 0.6
DISTANCES = ("near", "mid", "far")
CANDIDATES = (
    Configuration("GGGG"),
    Configuration("MMMM"),
    Configuration("MMMM", 16),
    Configuration("MMMM", 28),
    Configuration("WWWW"),
    Configuration("MWWW"),
    Configuration("WWWM"),
    Configuration("WMWM"),
    Configuration("SSSS"),
    Configuration("PPPP"),
    Configuration("HHHH"),
    Configuration("PHPH"),
    Configuration("DDDD"),
    Configuration("DDDM"),
    Configuration("DMDM"),
)
BASELINE = Configuration("MMMM")


def write_json(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    staged = path.with_suffix(".tmp")
    staged.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    staged.replace(path)


def retrieval_split(count: int, length: int, seed: int) -> tuple[Tensor, Tensor, Tensor]:
    generator = torch.Generator().manual_seed(seed)
    rng = random.Random(seed)
    tokens = torch.randint(13, 40, (count, length), generator=generator)
    answers = torch.randint(0, 8, (count, 4), generator=generator)
    target = torch.randint(0, 4, (count,), generator=generator)
    distances = torch.arange(count) % len(DISTANCES)
    locations = range(0, length - 2, 2)
    pools = (
        [pos for pos in locations if length - pos - 2 <= 10],
        [pos for pos in locations if 20 <= length - pos - 2 <= 36],
        [pos for pos in locations if length - pos - 2 >= 3 * length // 4],
    )
    for row, bucket in enumerate(distances.tolist()):
        mark = int(target[row])
        position = rng.choice(pools[bucket])
        others = iter(rng.sample([p for p in locations if p != position], 3))
        for index in range(4):
            slot = position if index == mark else next(others)
            tokens[row, slot] = index + 9
            tokens[row, slot + 1] = answers[row, index] + 1
        tokens[row, -1] = mark + 9
    return tokens, answers.gather(1, target[:, None]).squeeze(1), distances


@torch.no_grad()
def architecture_checks(device: torch.device, bf16: bool) -> dict:
    torch.manual_seed(91)
    model = MLA(8).to(device).eval()
    sample = torch.randn(2, 19, WIDTH, device=device)
    positions = torch.arange(sample.size(1), device=device)
    full = visibility(positions, positions)
    split = 11
    with torch.autocast(device.type, dtype=torch.bfloat16, enabled=bf16):
        query, q_rope, cache = model.project(sample, positions)
        reference = model.reconstruct(query, q_rope, cache, full)
        latent = model.latent_attention(model.absorb(query, q_rope), cache, full)
        first_query, first_rope, prefix = model.project(sample[:, :split], positions[:split])
        tail_query, tail_rope, tail = model.project(sample[:, split:], positions[split:])
        first = model.latent_attention(
            model.absorb(first_query, first_rope), prefix, full[:split, :split]
        )
        decoded = model.latent_attention(
            model.absorb(tail_query, tail_rope), torch.cat((prefix, tail), dim=1), full[split:]
        )
        cached = torch.cat((first, decoded), dim=1)
    tolerances = {"rtol": 0.04, "atol": 0.013} if bf16 else {"rtol": 2e-5, "atol": 2e-6}
    torch.testing.assert_close(latent, reference, **tolerances)
    torch.testing.assert_close(cached, latent, **tolerances)
    selector = torch.randn(2, positions.numel(), positions.numel(), device=device)
    assert torch.equal(keep_top(selector, full, positions.numel()), full.expand_as(selector))
    sparse = keep_top(selector, full, 8)
    assert not (sparse & ~full).any() and int(sparse.sum(-1).max()) == 8

    query, key, value = (torch.randn(2, 2, 11, 4, device=device) for _ in range(3))
    query, key = F.normalize(query, dim=-1), F.normalize(key, dim=-1)
    gate = torch.rand_like(key) * 0.09 + 0.90
    beta = torch.rand_like(key[..., :1])
    parallel = delta_parallel(query, key, value, gate, beta)
    recursive = delta_recurrent(query, key, value, gate, beta)
    torch.testing.assert_close(parallel, recursive, rtol=2e-5, atol=2e-6)

    causal_errors = {}
    for kind in "MWSPHDG":
        config = Configuration(kind)
        lm = RetrievalModel(config).to(device).eval()
        tokens = torch.randint(0, 40, (2, 37), device=device)
        alternate = tokens.clone()
        alternate[:, 31:] = torch.randint_like(alternate[:, 31:], 0, 40)
        original = lm(tokens, all_positions=True)[0][:, :31]
        perturbed = lm(alternate, all_positions=True)[0][:, :31]
        torch.testing.assert_close(perturbed, original, rtol=2e-5, atol=2e-6)
        causal_errors[kind] = float((perturbed - original).abs().max())
    return {
        "dtype": str(cache.dtype),
        "reconstructed_vs_absorbed_max_abs": float((latent - reference).abs().max()),
        "chunked_vs_full_max_abs": float((cached - latent).abs().max()),
        "cache_bytes_per_token_per_layer": cache.element_size() * cache.size(-1),
        "delta_parallel_vs_recurrent_max_abs": float((parallel - recursive).abs().max()),
        "causal_prefix_max_abs": causal_errors,
        "sparse_topk_all_matches_causal_mask": True,
    }


@torch.inference_mode()
def score(model: RetrievalModel, data: tuple[Tensor, Tensor, Tensor], bf16: bool) -> dict:
    tokens, labels, buckets = data
    model.eval()
    with torch.autocast(tokens.device.type, dtype=torch.bfloat16, enabled=bf16):
        logits = torch.cat([model(rows)[0].float() for rows in tokens.split(BATCH)])
    predictions = logits.argmax(dim=-1)
    return {
        "answer_nll": float(F.cross_entropy(logits, labels)),
        "exact_match": float((predictions == labels).float().mean()),
        "distance_exact_match": {
            name: float((predictions[buckets == index] == labels[buckets == index]).float().mean())
            for index, name in enumerate(DISTANCES)
        },
        "examples": labels.numel(),
        "context": tokens.size(1),
    }


def train(
    config: Configuration, data: tuple[Tensor, Tensor, Tensor], updates: int, seed: int, bf16: bool
) -> tuple[RetrievalModel, dict]:
    tokens, labels, _ = data
    torch.manual_seed(seed)
    model = RetrievalModel(config).to(tokens.device).train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.003)
    generator = torch.Generator().manual_seed(seed)
    update_ids = torch.randint(tokens.size(0), (updates, BATCH), generator=generator).to(
        tokens.device
    )
    curve = []
    for index, ids in enumerate(update_ids, start=1):
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(tokens.device.type, dtype=torch.bfloat16, enabled=bf16):
            logits, auxiliary = model(tokens[ids])
            answer_loss = F.cross_entropy(logits.float(), labels[ids])
            loss = answer_loss + 0.1 * auxiliary
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        if index in (1, updates) or index % 40 == 0:
            point = float(answer_loss.detach())
            assert math.isfinite(point), (config, seed, index)
            curve.append(
                {"update": index, "answer_nll": point, "indexer_loss": float(auxiliary.detach())}
            )
    return model, {
        "seed": seed,
        "updates": updates,
        "training_tokens": updates * BATCH * tokens.size(1),
        "parameters": sum(p.numel() for p in model.parameters()),
        "curve": curve,
    }


def device_data(
    data: tuple[Tensor, Tensor, Tensor], device: torch.device
) -> tuple[Tensor, Tensor, Tensor]:
    return data[0].to(device), data[1].to(device), data[2].to(device)


def experiment(args: argparse.Namespace) -> None:
    device = torch.device(args.device)
    torch.set_num_threads(2)
    if device.type == "cuda":
        if torch.cuda.device_count() != 1:
            raise ValueError("Expose one accelerator to the experiment process")
        if args.bf16 and not torch.cuda.is_bf16_supported():
            raise ValueError("BF16 execution is unavailable")
    properties = torch.cuda.get_device_name() if device.type == "cuda" else "CPU"
    checks = architecture_checks(device, args.bf16)
    summary = {
        "device": properties,
        "torch": torch.__version__,
        "bf16": args.bf16,
        "architecture_checks": checks,
    }
    print("Architecture checks passed", flush=True)
    if args.check_only:
        write_json(args.output, summary)
        return
    if args.data_dir is None:
        raise ValueError("Specify --data-dir for generated training and evaluation splits")
    args.data_dir.mkdir(parents=True, exist_ok=True)
    splits = {
        "train": retrieval_split(1400, CONTEXT, 100),
        "calibration": retrieval_split(240, EVAL_CONTEXT, 200),
        "holdout_short": retrieval_split(300, CONTEXT, 301),
        "holdout_long": retrieval_split(300, EVAL_CONTEXT, 302),
    }
    for name, data in splits.items():
        torch.save(
            dict(zip(("tokens", "labels", "distance"), data, strict=True)),
            args.data_dir / f"{name}.pt",
        )
    training = device_data(splits["train"], device)
    calibration = device_data(splits["calibration"], device)
    costs = {config.name: config.cache_budget(EVAL_CONTEXT) for config in CANDIDATES}
    budget = int(BUDGET_RATIO * costs[BASELINE.name])
    summary.update(
        screen={},
        calibration_cache_budget_bytes=budget,
        estimated_persistent_state_bytes=costs,
    )
    for config in CANDIDATES:
        model, fit = train(config, training, args.screen_updates, 11, args.bf16)
        readout = score(model, calibration, args.bf16)
        summary["screen"][config.name] = {
            "config": asdict(config),
            "training": fit,
            "calibration": readout,
        }
        write_json(args.output, summary)
        print(f"{config.name:9} calibration NLL {readout['answer_nll']:.4f}", flush=True)

    def eligible(config: Configuration) -> bool:
        return costs[config.name] <= budget

    def priority(config: Configuration) -> tuple[float, float, int, str]:
        values = summary["screen"][config.name]["calibration"]
        return (
            -values["distance_exact_match"]["far"],
            values["answer_nll"],
            costs[config.name],
            config.name,
        )

    finalists = sorted(filter(eligible, CANDIDATES), key=priority)[:3]
    summary["frozen_finalists"] = [config.name for config in finalists]
    # Selection ends before any held-out evaluation.
    summary["holdout"] = {config.name: [] for config in (BASELINE, *finalists)}
    write_json(args.output, summary)
    short = device_data(splits["holdout_short"], device)
    long = device_data(splits["holdout_long"], device)
    for config in (BASELINE, *finalists):
        for seed in (23, 37):
            model, fit = train(config, training, args.final_updates, seed, args.bf16)
            row = {
                "training": fit,
                "short": score(model, short, args.bf16),
                "long": score(model, long, args.bf16),
            }
            summary["holdout"][config.name].append(row)
            write_json(args.output, summary)
        print(f"{config.name} held-out seeds complete", flush=True)
    summary["completed"] = True
    write_json(args.output, summary)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--bf16", action="store_true")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--data-dir", type=Path)
    parser.add_argument("--screen-updates", type=int, default=160)
    parser.add_argument("--final-updates", type=int, default=240)
    parser.add_argument("--check-only", action="store_true")
    args = parser.parse_args()
    if min(args.screen_updates, args.final_updates) <= 0:
        parser.error("Update counts must be positive")
    experiment(args)


if __name__ == "__main__":
    main()
