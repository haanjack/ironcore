# Copyright (c) 2025-2026 Jaegeun Han
#
# SPDX-License-Identifier: Apache-2.0

"""Compare paged attention and full GRPO rollout on one CUDA device.

Run with ``python -m tests.benchmarks.benchmark_paged_decode`` after installing TileLang.

Export the last historical Triton implementation with
``git show 39921590:ironcore/layers/triton_paged_attention.py > /tmp/legacy_paged_attention.py``.
Pass ``--legacy-triton-source /tmp/legacy_paged_attention.py`` to measure it and
``--vllm-triton`` to include installed vLLM's direct paged Triton kernel.
"""

import argparse
import json
from collections.abc import Callable
from hashlib import sha256
from importlib.metadata import version
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
from statistics import median
from time import perf_counter
from types import SimpleNamespace
from unittest.mock import patch

import torch
from tests.fixtures.config_fixtures import create_test_config

from ironcore.alignment.rollout import generate_rollouts_paged
from ironcore.config.config_model import KVCacheConfig, PositionalEmbeddingConfig
from ironcore.global_vars import global_states_cleanup, set_global_states
from ironcore.language_model import LanguageModel
from ironcore.layers.attention import Attention
from ironcore.layers.block_kv_cache import BlockKVCacheManager
from ironcore.layers.paged_attention import try_paged_decode
from ironcore.parallel import parallel_states


def measure(calls: dict[str, Callable], trials: int, iterations: int) -> dict:
    """Time warmed calls and include CPU dispatch and device synchronization."""
    measurements = {name: [] for name in calls}
    for call in calls.values():
        for _ in range(3):
            call()
    torch.cuda.synchronize()
    order = list(calls)
    for trial in range(trials):
        for name in order[trial % len(order) :] + order[: trial % len(order)]:
            torch.cuda.synchronize()
            start = perf_counter()
            for _ in range(iterations):
                calls[name]()
            torch.cuda.synchronize()
            measurements[name].append((perf_counter() - start) * 1000 / iterations)
    return {
        name: {"median_ms": median(samples), "samples_ms": samples}
        for name, samples in measurements.items()
    }


def flashinfer_decode(query, keys, values, page_tables, lengths, page_size):
    from flashinfer.decode import BatchDecodeWithPagedKVCacheWrapper

    page_counts = (lengths + page_size - 1) // page_size
    page_numbers = torch.arange(page_tables.size(1), device=query.device)
    pages = page_tables[page_numbers < page_counts[:, None]].int()
    indptr = torch.cat((page_counts.new_zeros(1), page_counts.cumsum(0))).int()
    last_page_len = ((lengths - 1) % page_size + 1).int()
    workspace = torch.empty(32 * 1024**2, device=query.device, dtype=torch.uint8)
    wrapper = BatchDecodeWithPagedKVCacheWrapper(workspace, "NHD", use_tensor_cores=True)

    def plan():
        wrapper.plan(
            indptr,
            pages,
            last_page_len,
            query.size(2),
            keys.size(2),
            query.size(3),
            page_size,
            q_data_type=query.dtype,
        )

    def run():
        return wrapper.run(query.squeeze(1), (keys, values)).flatten(1).unsqueeze(1)

    def plan_and_run():
        plan()
        return run()

    plan()
    return {"flashinfer_run": run, "flashinfer_plan_and_run": plan_and_run}


def load_legacy_triton(source: Path):
    spec = spec_from_file_location("legacy_triton_paged_attention", source)
    if spec is None or spec.loader is None:
        raise ValueError(f"Expected a Python source file, got {source}")
    module = module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.triton_paged_attention


def legacy_triton_decode(kernel, query, keys, values, page_tables, lengths):
    _, groups, page_size, _ = keys.shape
    return kernel(
        query, keys, values, page_tables, lengths, query.size(2), groups, page_size
    ).flatten(2)


def vllm_triton_decode(query, keys, values, page_tables, lengths, max_length):
    cudnn_sdp = torch.backends.cuda.cudnn_sdp_enabled()
    try:
        from vllm.v1.attention.ops.triton_unified_attention import unified_attention
    finally:
        # Importing the vLLM CUDA platform can change PyTorch's backend selection.
        torch.backends.cuda.enable_cudnn_sdp(cudnn_sdp)

    q = query.squeeze(1)
    batch, heads, head_dim = q.shape
    block_table, seq_lens = page_tables.int(), lengths.int()
    offsets = torch.arange(batch + 1, device=q.device, dtype=torch.int32)
    output = torch.empty_like(q)
    # Use the default vLLM split-K settings and preallocate its scratch buffers.
    threshold = 128 // keys.size(2)
    segments = 16
    scratch_shape = (batch, heads, segments)
    partials = torch.empty((*scratch_shape, head_dim), device=q.device, dtype=torch.float32)
    partial_max = torch.empty(scratch_shape, device=q.device, dtype=torch.float32)
    partial_sum = torch.empty_like(partial_max)

    def run():
        unified_attention(
            q=q,
            k=keys,
            v=values,
            out=output,
            cu_seqlens_q=offsets,
            max_seqlen_q=1,
            seqused_k=seq_lens,
            max_seqlen_k=max_length,
            softmax_scale=head_dim**-0.5,
            causal=True,
            window_size=(-1, -1),
            block_table=block_table,
            softcap=0,
            q_descale=None,
            k_descale=None,
            v_descale=None,
            seq_threshold_3D=threshold,
            num_par_softmax_segments=segments,
            softmax_segm_output=partials,
            softmax_segm_max=partial_max,
            softmax_segm_expsum=partial_sum,
        )
        return output.flatten(1).unsqueeze(1)

    return run


def bench_attention(batch, context, heads, groups, head_dim, dtype, args):
    device = torch.device("cuda")
    config = create_test_config(
        d_model=heads * head_dim,
        num_attention_heads=heads,
        num_attention_groups=groups,
        head_dim=head_dim,
    )
    config.model.kv_cache = KVCacheConfig(use_paged=True, max_seq_length=context)
    cache = BlockKVCacheManager(config)
    cache.initialize(batch, 1, device, dtype)
    attention = Attention(config).eval()

    # Interleave physical pages and use different lengths in each logical sequence.
    ids = list(reversed(range(batch)))
    rows = torch.tensor(ids, device=device)
    lengths = context - torch.arange(batch, device=device) * (max(context // (2 * batch), 1))
    cache.tokens_written[rows] = lengths
    page_size = cache.block_size
    page_counts = (lengths + page_size - 1) // page_size
    pages = torch.randperm(cache.num_physical_blocks, device=device).view_as(cache.block_tables)
    page_numbers = torch.arange(pages.size(1), device=device)
    cache.block_tables[rows] = torch.where(page_numbers < page_counts[:, None], pages, -1)
    cache.num_valid_blocks[rows] = page_counts
    keys, values = cache.physical_key_caches[0].normal_(), cache.physical_value_caches[0].normal_()
    query = torch.randn(batch, 1, heads, head_dim, device=device, dtype=dtype)
    mask = (torch.arange(context, device=device) < lengths[:, None])[:, None, None, :]

    def torch_decode():
        full_keys, full_values = cache.get_layer_kv_gathered_batched(0, ids)
        return attention(query, full_keys, full_values, mask)

    def tilelang_decode():
        output = try_paged_decode(
            query, keys, values, cache.block_tables, cache.tokens_written, rows, None
        )
        if output is None:
            raise RuntimeError("TileLang paged decode is unavailable for this input")
        return output

    expected = torch_decode()
    calls = {"torch": torch_decode, "tilelang": tilelang_decode}
    prepared_tables = cache.block_tables[rows]
    if args.legacy_triton is not None:
        # Restore the old backend's native page layout once, outside decode timing.
        legacy_keys = keys.transpose(1, 2).contiguous()
        legacy_values = values.transpose(1, 2).contiguous()
        calls["legacy_triton"] = lambda: legacy_triton_decode(
            args.legacy_triton, query, legacy_keys, legacy_values, prepared_tables, lengths
        )
    if args.vllm_triton:
        calls["vllm_triton"] = vllm_triton_decode(
            query, keys, values, prepared_tables, lengths, context
        )
    if args.flashinfer:
        calls.update(flashinfer_decode(query, keys, values, prepared_tables, lengths, page_size))
    errors = {}
    for name, call in calls.items():
        output = call()
        torch.testing.assert_close(output, expected, atol=0.004, rtol=0.02)
        errors[name] = (output.float() - expected.float()).abs().max().item()

    result = measure(calls, args.trials, args.iterations)
    for name, timing in result.items():
        timing["max_abs_error"] = errors[name]
    return {
        "batch": batch,
        "context": context,
        "heads": heads,
        "groups": groups,
        "head_dim": head_dim,
        "results": result,
    }


def bench_rollout(context, dtype, args):
    device = torch.device("cuda")
    prompts, group_size = 2, 4
    cache_slots = prompts * (1 + group_size)
    max_length = context + args.new_tokens
    vocab_size = 4096
    config = create_test_config(
        d_model=512,
        d_ffn=1536,
        num_layers=4,
        num_attention_heads=8,
        num_attention_groups=2,
        head_dim=64,
        max_seq_len=max_length,
        precision=str(dtype).removeprefix("torch."),
        use_flash_attn=torch.cuda.get_device_capability()[0] >= 8,
    )
    config.model.positional_embedding = PositionalEmbeddingConfig(type="rope")
    config.model.kv_cache = KVCacheConfig(
        use_paged=True, max_batch_size=cache_slots, max_seq_length=max_length
    )
    tokenizer = SimpleNamespace(vocab_size=vocab_size, padded_vocab_size=vocab_size)

    with patch("ironcore.global_vars.build_tokenizer", return_value=tokenizer):
        set_global_states(config)
    parallel_states.initialize_model_parallel(1, 1)
    try:
        model = LanguageModel(config).to(device=device, dtype=dtype).eval()
        model.initialize_cache(cache_slots, device, dtype)
        input_ids = torch.randint(3, vocab_size, (prompts, context), device=device)
        lengths = torch.tensor([context, context - context // 4], device=device)

        def rollout(backend):
            config.model.kv_cache.paged_decode_backend = backend
            return generate_rollouts_paged(
                model,
                input_ids,
                group_size,
                [{} for _ in range(prompts)],
                max_new_tokens=args.new_tokens,
                do_sample=False,
                prompt_lengths=lengths,
            )

        def verify_dispatch(*args, **kwargs):
            output = try_paged_decode(*args, **kwargs)
            assert output is not None, "TileLang dispatch fell back during the measured workload"
            return output

        expected = rollout("torch")
        with patch(
            "ironcore.models.transformer.try_paged_decode", side_effect=verify_dispatch
        ) as dispatch:
            actual = rollout("auto")
            assert dispatch.call_count == config.model.num_layers * (args.new_tokens - 1)
        same_tokens = torch.equal(actual.response_ids, expected.response_ids)
        logprob_error = None
        if same_tokens:
            logprob_error = (
                (actual.old_token_log_probs - expected.old_token_log_probs).abs().max().item()
            )
        calls = {"torch": lambda: rollout("torch"), "tilelang": lambda: rollout("auto")}
        if args.legacy_triton is not None:

            def legacy_dispatch(query, keys, values, tables, lengths, rows, mask, scale):
                assert mask is None and scale is None
                # The old gather accepts strides. Reuse the active rollout's pages.
                return legacy_triton_decode(
                    args.legacy_triton,
                    query,
                    keys.transpose(1, 2),
                    values.transpose(1, 2),
                    tables[rows],
                    lengths[rows],
                )

            def legacy_rollout():
                with patch("ironcore.models.transformer.try_paged_decode", new=legacy_dispatch):
                    return rollout("auto")

            legacy = legacy_rollout()
            torch.testing.assert_close(legacy.response_ids, expected.response_ids)
            torch.testing.assert_close(
                legacy.old_token_log_probs, expected.old_token_log_probs, atol=0.025, rtol=0
            )
            calls["legacy_triton"] = legacy_rollout

        result = measure(calls, args.trials, 1)
        for timing in result.values():
            timing["tokens_per_second"] = (
                1000 * prompts * group_size * args.new_tokens / timing["median_ms"]
            )
        return {
            "context": context,
            "same_tokens": same_tokens,
            "max_logprob_error": logprob_error,
            "results": result,
        }
    finally:
        parallel_states.destroy_model_parallel()
        global_states_cleanup()


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dtype", choices=("bfloat16", "float16"), default="bfloat16")
    parser.add_argument("--trials", type=int, default=7)
    parser.add_argument("--iterations", type=int, default=40, help="Attention calls per sample")
    parser.add_argument("--new-tokens", type=int, default=32)
    parser.add_argument("--flashinfer", action="store_true")
    parser.add_argument(
        "--legacy-triton-source", type=Path, help="IronCore's historical Triton module"
    )
    parser.add_argument(
        "--vllm-triton", action="store_true", help="Include vLLM's direct paged attention"
    )
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.trials < 1 or args.iterations < 1 or args.new_tokens < 2:
        parser.error("Use positive trial and iteration counts and at least two new tokens")
    args.legacy_triton = (
        load_legacy_triton(args.legacy_triton_source) if args.legacy_triton_source else None
    )

    torch.manual_seed(42)
    dtype = getattr(torch, args.dtype)
    report = {
        "gpu": torch.cuda.get_device_name(),
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "tilelang": version("tilelang"),
        "flashinfer": version("flashinfer-python") if args.flashinfer else None,
        "triton": version("triton") if args.legacy_triton or args.vllm_triton else None,
        "legacy_triton_source_sha256": (
            sha256(args.legacy_triton_source.read_bytes()).hexdigest()
            if args.legacy_triton_source
            else None
        ),
        "vllm": version("vllm") if args.vllm_triton else None,
        "dtype": args.dtype,
        "trials": args.trials,
        "iterations": args.iterations,
        "rollout_new_tokens": args.new_tokens,
        "attention": [
            bench_attention(*shape, dtype, args)
            for shape in (
                (1, 128, 8, 2, 64),
                (1, 2048, 8, 2, 64),
                (8, 512, 8, 2, 64),
                (16, 2048, 16, 4, 128),
            )
        ],
        "rollout": [bench_rollout(context, dtype, args) for context in (512, 2048)],
    }
    output = json.dumps(report, indent=2, allow_nan=False)
    if args.output:
        args.output.write_text(output + "\n")
    print(output)


if __name__ == "__main__":
    main()
