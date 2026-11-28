"""Shared device, reproducibility and output contract for the Lab campaign."""

from __future__ import annotations

import json
import math
import os
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

ROOT = Path(os.environ.get("LAB_OUTPUT_DIR", Path.cwd())).resolve()
DATA = Path(os.environ.get("LAB_DATA_DIR", ROOT / "data")).resolve()
DEVICE = torch.device("cuda")
DEFAULT_SEED = 42


def check_device():
    assert torch.cuda.device_count() == 1
    assert "RTX 3090" in torch.cuda.get_device_name()
    assert torch.cuda.is_bf16_supported(including_emulation=False)
    torch.set_num_threads(2)
    torch.manual_seed(DEFAULT_SEED)
    probe = nn.Linear(8, 8).cuda()
    with bf16():
        assert probe(torch.ones((2, 8), device=DEVICE)).dtype == torch.bfloat16
    print(
        f"{torch.cuda.get_device_name()} · BF16 Tensor Core dtype · {torch.__version__}", flush=True
    )


def bf16():
    return torch.autocast("cuda", dtype=torch.bfloat16)


def write(path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    staged = path.with_suffix(path.suffix + ".tmp")
    staged.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n")
    staged.replace(path)


def measured(exp_id, metrics, note, raw, *, precision="BF16 autocast · FP32 optimizer"):
    device = torch.cuda.get_device_name()
    assert "RTX 3090" in device
    assert metrics and all(m["readings"] for m in metrics)
    payload = {
        "id": exp_id,
        "status": "measured",
        "device": device,
        "precision": precision,
        "torch": str(torch.__version__),
        "metrics": metrics,
        "note": note,
        "evidence": raw,
    }
    write(ROOT / "results" / f"{exp_id}.json", payload)
    print(f"{exp_id} completed", flush=True)


def metric(label, readings, unit=None):
    if isinstance(readings, (int, float)):
        readings = [("", readings)]
    values = [{"condition": name, "value": float(value)} for name, value in readings]
    assert values and all(math.isfinite(r["value"]) for r in values), (label, values)
    return {"label": label, "unit": unit, "readings": values}


def cuda(array, dtype=torch.float32):
    return torch.as_tensor(np.asarray(array), dtype=dtype, device=DEVICE)


def timed(call, *args):
    torch.cuda.synchronize()
    start = perf_counter()
    value = call(*args)
    torch.cuda.synchronize()
    return value, (perf_counter() - start) * 1e3


def mse(left, right):
    return F.mse_loss(left.float(), right.float())


def fit(
    model,
    inputs,
    targets,
    updates,
    *,
    loss=F.cross_entropy,
    seed=42,
    batch=96,
    lr=0.003,
    optimizer=None,
):
    rng = torch.Generator(device=DEVICE).manual_seed(seed)
    model.train()
    opt = optimizer if optimizer is not None else torch.optim.AdamW(model.parameters(), lr=lr)
    first, last = None, None
    for _ in range(updates):
        choose = torch.randint(len(inputs), (batch,), generator=rng, device=DEVICE)
        opt.zero_grad(set_to_none=True)
        with bf16():
            value = model(inputs[choose])
            error = loss(value.float(), targets[choose])
        error.backward()
        opt.step()
        first = error.detach() if first is None else first
        last = error.detach()
    model.eval()
    return {"steps": updates, "first_loss": first.item(), "last_loss": last.item()}


def mlp(in_features, out_features, seed=42, hidden=96):
    torch.manual_seed(seed)
    return nn.Sequential(
        nn.Linear(in_features, hidden),
        nn.GELU(),
        nn.Linear(hidden, hidden),
        nn.GELU(),
        nn.Linear(hidden, out_features),
    ).cuda()
