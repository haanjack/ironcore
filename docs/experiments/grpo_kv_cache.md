# GRPO KV cache benchmarks

The default GRPO path concatenates dense KV. Preallocated dense KV writes into a request-local buffer. The paged path batches prefill, imports valid KV into pages, and uses TileLang for supported decode inputs.

## Recorded GSM8K rollout replay

Qwen2.5-0.5B-Instruct base weights, one NVIDIA TITAN RTX, FP16. The replay uses responses recorded at GRPO steps 10, 50, 100, 150, 200, and 250. Each of the 12 batches has two prompts and eight completions per prompt. Recoded responses contain 49,657 output tokens for 192 completions, four tokens fewer than the corresponding training logs. Prompt length p50/p90 is 132/154 tokens. Response length p50/p90 is 233/415 tokens, with a maximum of 1,024.

The runs replay identical tokens and EOS positions and rotate the order of the three modes across batches. Throughput counts useful output tokens including EOS and excludes padding. Wall time includes cache setup, prefill, and autoregressive decode. Peak allocation includes model weights and intermediate tensors as reported by PyTorch. Concatenated and preallocated dense KV produced identical per-token log probabilities in this replay.

| Rollout KV | Total time (s) | Output tok/s | Peak allocated GiB |
|---|---:|---:|---:|
| Concatenated dense | 117.269 | 423.4 | 1.585 |
| Preallocated dense | 119.486 | 415.6 | 1.369 |
| Paged TileLang | 112.319 | 442.1 | 1.296 |

TileLang reached 394.0 tok/s versus 368.0 for concatenated KV in the seven batches whose longest completion reached 512 tokens. In the other five batches, concatenated KV reached 547.2 tok/s versus 541.4 for TileLang. Preallocated KV reduced peak allocation by 13.6% versus concatenation over the replay.

## Controlled prefill comparison

One RTX 3090, BF16, a synthetic four-layer model (hidden size 512, eight Q heads, two KV heads, head size 64), and 32 new tokens. GRPO used two prompts with lengths equal to the context column and 75% of that value, with four completions each. Times are end-to-end medians of five warmed trials. Greedy token IDs matched across modes.

| Workload | Context | Dense PyTorch (ms) | Previous paged PyTorch (ms) | Previous paged TileLang (ms) | Batch prefill + paged PyTorch (ms) | Batch prefill + TileLang (ms) |
|---|---:|---:|---:|---:|---:|---:|
| Single request | 512 | 68.7 | 112.3 | 98.4 | 92.7 | 78.8 |
| Single request | 2048 | 70.3 | 168.2 | 151.8 | 92.7 | 79.1 |
| GRPO | 512 | 74.3 | 184.9 | 117.1 | 149.9 | 81.1 |
| GRPO | 2048 | 87.6 | 289.9 | 218.3 | 158.8 | 84.0 |

In the GRPO 2048 case, batch prefill including the page import took 5.8 ms versus 136.3 ms with sequential paged prefill. The single-request dense baseline uses an in-place generation cache. The GRPO dense baseline uses concatenated KV.

## GRPO batch scaling

One TITAN RTX, FP16, the same synthetic four-layer model, four completions per prompt, and 32 new tokens. Both paths used PyTorch for prefill. Each context column shows concatenated dense KV and paged TileLang throughput in output tok/s. Greedy outputs matched across all cases.

| Concurrent completions | 512-token context (dense / TileLang) | 2048-token context (dense / TileLang) |
|---:|---:|---:|
| 8 | 3,261 / 2,738 | 2,400 / 2,669 |
| 16 | 6,450 / 5,141 | 3,437 / 4,610 |
| 32 | 10,069 / 9,005 | 3,900 / 7,298 |
| 64 | 13,669 / 13,854 | 4,506 / 11,053 |

## Kernel comparison with archived Triton

RTX 3090 BF16, eight Q heads, two KV heads, head size 64. Median decode call in microseconds, after JIT warmup. The historical IronCore kernel was recorded from `39921590`. The vLLM kernel reads the pages directly.

| Batch | Context | Historical IronCore Triton (µs) | vLLM Triton (µs) | TileLang (µs) |
|---:|---:|---:|---:|---:|
| 1 | 128 | 112.3 | 44.1 | 16.5 |
| 1 | 2048 | 239.6 | 44.5 | 16.7 |
| 8 | 512 | 148.4 | 43.7 | 16.8 |
| 16 | 2048 | 1416.8 | 80.8 | 77.6 |

The [paged decode benchmark](../../tests/benchmarks/benchmark_paged_decode.py) includes the historical and vLLM Triton comparators. The [measurement data](assets/grpo_kv_cache_results.json) contains the latency samples and length metadata. Use the [GRPO options guide](../alignment.md#rollout-kv-cache) to configure the backends.
