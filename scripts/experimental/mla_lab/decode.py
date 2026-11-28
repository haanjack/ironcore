"""Compare PyTorch and the pinned FlashMLA paged dense-decode contract."""

from __future__ import annotations

import argparse
import math
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from statistics import median

import torch
import torch.nn.functional as F
from experiment import write_json
from torch import Tensor
from torch.nn.attention import SDPBackend, sdpa_kernel

FLASH_MLA_REVISION = "4f38f29ef6793c228363e4af5be66d44e81167ba"
PAGE = 64
HEADS = 64
KEY_DIM = 576
VALUE_DIM = 512
SCALE = 1 / math.sqrt(KEY_DIM)
BACKENDS = (SDPBackend.MATH, SDPBackend.FLASH_ATTENTION, SDPBackend.EFFICIENT_ATTENTION)


@dataclass
class Inputs:
    query: Tensor
    pages: Tensor
    table: Tensor
    lengths: Tensor
    mask: Tensor

    def gather(self) -> Tensor:
        return self.pages[self.table].flatten(1, 2)


def fixture(batch: int, length: int, query_tokens: int, device: torch.device) -> Inputs:
    count = batch * (length // PAGE)
    generator = torch.Generator(device=device).manual_seed(330)
    make = torch.randn
    query = make(batch, query_tokens, HEADS, KEY_DIM, device=device, generator=generator) * 0.1
    pages = make(count, PAGE, 1, KEY_DIM, device=device, generator=generator) * 0.1
    table = torch.randperm(count, device=device, generator=generator).reshape(batch, -1)
    lengths = torch.full((batch,), length, dtype=torch.int32, device=device)
    lengths[1::2] -= PAGE // 2
    query_position = lengths[:, None] - torch.arange(query_tokens, 0, -1, device=device)
    mask = torch.arange(length, device=device)[None, None, :] <= query_position[:, :, None]
    return Inputs(query.bfloat16(), pages.bfloat16(), table.int(), lengths, mask[:, None])


def eager(query: Tensor, memory: Tensor, mask: Tensor) -> Tensor:
    query = query.transpose(1, 2).float()
    key = memory.transpose(1, 2).float()
    weights = ((query @ key.transpose(-1, -2)) * SCALE).masked_fill(~mask, -torch.inf)
    return (weights.softmax(-1) @ key[..., :VALUE_DIM]).transpose(1, 2)


def sdpa(query: Tensor, memory: Tensor, mask: Tensor | None) -> Tensor:
    key = memory.transpose(1, 2).expand(-1, HEADS, -1, -1)
    result = F.scaled_dot_product_attention(
        query.transpose(1, 2), key, key[..., :VALUE_DIM], attn_mask=mask, scale=SCALE
    )
    return result.transpose(1, 2)


def timings(call: Callable[[], Tensor], samples: int) -> dict:
    for _ in range(5):
        call()
    torch.cuda.synchronize()
    active = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    events = [
        (torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True))
        for _ in range(samples)
    ]
    for start, stop in events:
        start.record()
        call()
        stop.record()
    torch.cuda.synchronize()
    elapsed = sorted(start.elapsed_time(stop) for start, stop in events)
    return {
        "median_ms": median(elapsed),
        "p95_ms": elapsed[math.ceil(0.95 * samples) - 1],
        "peak_extra_allocator_bytes": torch.cuda.max_memory_allocated() - active,
    }


def evaluate(call: Callable[[], Tensor], reference: Tensor, samples: int) -> dict:
    found = call()
    torch.testing.assert_close(found.float(), reference, atol=0.001, rtol=0.03)
    error = float((found.float() - reference).abs().max())
    del found
    return {"status": "measured", "max_abs_error_vs_fp32": error} | timings(call, samples)


def flashmla_status(requested: bool) -> dict:
    if torch.version.hip or not torch.version.cuda:
        return {"status": "unavailable", "reason": "The pinned dense CUDA kernel requires SM90."}
    if torch.cuda.get_device_capability() != (9, 0):
        return {"status": "unavailable", "reason": "The pinned dense CUDA kernel requires SM90."}
    return {"status": "enabled" if requested else "not_requested", "revision": FLASH_MLA_REVISION}


def compare(inputs: Inputs, samples: int, flash_status: dict) -> dict:
    contiguous = inputs.gather()
    ref = eager(inputs.query, contiguous, inputs.mask)
    mask = None if inputs.query.shape[:2] == (1, 1) else inputs.mask
    results = {
        "pytorch_fp32_eager": evaluate(
            lambda: eager(inputs.query, contiguous, inputs.mask), ref, samples
        )
    }

    def run_sdpa() -> Tensor:
        return sdpa(inputs.query, contiguous, mask)

    for backend in BACKENDS:
        with sdpa_kernel(backend):
            try:
                results[f"sdpa_{backend.name.casefold()}"] = evaluate(run_sdpa, ref, samples)
            except RuntimeError as error:
                if backend is SDPBackend.MATH:
                    raise
                results[f"sdpa_{backend.name.casefold()}"] = {
                    "status": "unavailable",
                    "reason": str(error).splitlines()[0],
                }

    with sdpa_kernel(SDPBackend.MATH):
        results["sdpa_math_with_page_gather"] = evaluate(
            lambda: sdpa(inputs.query, inputs.gather(), mask), ref, samples
        )

    if flash_status["status"] == "enabled":
        import flash_mla

        scheduler, placeholder = flash_mla.get_mla_metadata()

        def call_flash() -> Tensor:
            output, _ = flash_mla.flash_mla_with_kvcache(
                inputs.query,
                inputs.pages,
                inputs.table,
                inputs.lengths,
                VALUE_DIM,
                scheduler,
                placeholder,
                softmax_scale=SCALE,
                causal=True,
            )
            return output

        results["flashmla_paged"] = evaluate(call_flash, ref, samples)
    return results


@torch.inference_mode()
def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--flashmla", action="store_true", help="Use the pinned CUDA extension on SM90"
    )
    parser.add_argument("--samples", type=int, default=30)
    args = parser.parse_args()
    if args.samples < 2 or torch.cuda.device_count() != 1:
        parser.error("Expose one accelerator and use at least two timed samples")
    flash_status = flashmla_status(args.flashmla)
    if args.flashmla and flash_status["status"] != "enabled":
        parser.error(flash_status["reason"])
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("highest")
    result = {
        "device": torch.cuda.get_device_name(),
        "torch": torch.__version__,
        "query_cache_dtype": "bfloat16",
        "head_dim_key": KEY_DIM,
        "head_dim_value": VALUE_DIM,
        "flashmla": flash_status,
        "shapes": [],
    }
    device = torch.device("cuda")
    for batch in (1, 4):
        for length in (256, 1024, 4096):
            for query_tokens in (1, 4):
                inputs = fixture(batch, length, query_tokens, device)
                row = {
                    "batch": batch,
                    "context": length,
                    "query_tokens": query_tokens,
                    "heads": HEADS,
                    "page_size": PAGE,
                    "paged_cache_bytes": inputs.pages.nbytes,
                    "backends": compare(inputs, args.samples, flash_status),
                }
                result["shapes"].append(row)
                write_json(args.output, result)
                print(f"Batch {batch} · context {length} · query {query_tokens}", flush=True)
    result["completed"] = True
    write_json(args.output, result)


if __name__ == "__main__":
    main()
