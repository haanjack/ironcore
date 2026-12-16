# Alignment (DPO and GRPO)

> This guide covers how to configure and run alignment training. For loss formulas,
> advantage computation, KL estimator, and rollout internals, see the
> [Alignment system design](design/alignment.md).

## DPO vs GRPO

| | DPO | GRPO |
|---|---|---|
| Generation at train time | No | Yes |
| Data requirement | Pre-collected (chosen, rejected) pairs | Prompts only |
| Reward source | Implicit (preference pairs) | Explicit reward functions |
| Memory overhead | Low — no rollout buffers | Higher — rollout buffer + reference model |
| Trainer | `DPOTrainer` | `GRPOTrainer` |

---

## DPO

Set `data.task_type: dpo` and provide a preference dataset with `chosen` and `rejected` columns.

### Key config decisions

`concat_forward_passes: true` (default) runs chosen and rejected sequences in a single forward pass, saving one TP all-gather. Leave it on unless you're debugging.

`dpo_label_smoothing` adds ε smoothing to the preference target. The standard DPO default is `0.0`; values around 0.1–0.2 can help when preference data is noisy.

`dpo_beta` controls how strongly the loss penalizes deviation from the reference policy. Typical range: 0.1–0.5.

### Minimal DPO config

```yaml
data:
  task_type: dpo
  datasets:
    - source: my-org/preference-dataset
      chosen_column: chosen
      rejected_column: rejected

alignment:
  dpo_beta: 0.5
  concat_forward_passes: true
```

### DPO config reference

| Field | Default | Description |
|---|---|---|
| `alignment.dpo_beta` | `0.5` | β — preference strength |
| `alignment.dpo_label_smoothing` | `0.0` | Label smoothing ε |
| `alignment.concat_forward_passes` | `true` | Single forward pass for chosen+rejected |
| `alignment.metrics_interval` | `0` | Log extra metrics every N steps (0 = every step) |

---

## GRPO

Set `data.task_type: grpo` and provide a prompt dataset. The trainer generates completions, scores them with reward functions, and trains the policy.

### Rollout configuration

`grpo_group_size` (G) is the total number of completions sampled per prompt. Advantages are computed group-relative — all G completions for a prompt must be visible before normalization. With DP > 1, rewards are all-gathered across ranks before normalization.

`grpo_rollout_micro_group_size` controls how many completions are generated in parallel per step. Set lower to reduce peak memory during generation.

```yaml
alignment:
  grpo_group_size: 8                 # G completions per prompt
  grpo_rollout_micro_group_size: 2   # generate 2 at a time
```

### Rollout KV cache

The rollout chunk has `local_prompts × grpo_rollout_micro_group_size` active completions per GPU. `grpo_group_size` must be divisible by the rollout micro-group size. `grpo_update_micro_batch_size` controls reference scoring and policy updates independently. Leaving it unset gives the update the same completion count as one rollout chunk.

| Rollout KV mode | Alignment settings | Model settings |
|---|---|---|
| Concatenated dense KV (default) | Both KV flags `false` | No model setting required |
| Preallocated dense KV | `grpo_use_preallocated_kv: true` | No model setting required |
| Paged KV with TileLang dispatch | `grpo_use_paged_rollout: true` | `kv_cache.enabled: true`, `kv_cache.use_paged: true`, `kv_cache.paged_decode_backend: auto` |
| Paged KV with PyTorch | `grpo_use_paged_rollout: true` | Same paged settings with `kv_cache.paged_decode_backend: torch` |

For example, the following generates two completions per prompt per chunk and scores or trains on four completions per GPU per update micro-batch:

```yaml
model:
  kv_cache:
    enabled: true
    use_paged: true
    block_size: 16
    max_seq_length: 1280
    paged_decode_backend: auto
alignment:
  grpo_group_size: 8
  grpo_rollout_micro_group_size: 2
  grpo_update_micro_batch_size: 4
  grpo_use_paged_rollout: true
  grpo_use_preallocated_kv: false
  generation:
    max_new_tokens: 1024
```

The dense preallocated cache uses the padded prompt width plus the decode capacity from `max_new_tokens`. Paged KV shares full prompt pages across the completions in each chunk. Set its `max_seq_length` to cover the longest prompt plus the generation budget. Both cache modes use the policy's existing weights during rollout and generative evaluation. Eager cache storage is released before the update phase. Enable at most one of the two alignment KV flags. Models with Gemma 4's explicit shared KV layout use the default GRPO mode.

TileLang accelerates single-token decode with 16-token pages, head dimension 64 or 128, and at most 16 query heads per KV head. The CUDA path supports FP16 and BF16 on SM 8.x and FP16 on SM 7.5. CUDA Docker builds include TileLang. For a local install, use `pip install -e '.[tilelang]'`. The `auto` mode uses PyTorch paged attention when TileLang is unavailable or the input falls outside these constraints.

Set `alignment.grpo_paged_cuda_graph: true` to capture paged TileLang decode on native dense RoPE policies with TP=1 and CP=1. A single GPU or replicated DDP can use this option. The trainer retains the graph's KV pool through optimizer updates, and each rollout pre-fills the pool with the current policy weights. The graph is captured again if the rollout batch size or model storage changes. Other configurations use eager paged rollout. Size the persistent pool with `model.kv_cache.gpu_memory_utilization` when the update needs GPU memory headroom.

For BF16 LoRA training, `trainer.parameter_precision: model` stores the frozen base in BF16 when `model.precision: bfloat16`. This avoids re-casting frozen FP32 matrices during replay. `peft.lora.parameter_precision: float32` keeps the trainable adapters in FP32.

During BF16 graph decode, GRPO keeps transposed BF16 operands for FP32 LoRA adapters and copies the updated adapter values into those buffers after each optimizer step. The policy and optimizer continue to share the original FP32 parameters. The extra storage is two bytes per cached LoRA weight element.

On Qwen2, supported rank-32 Q/K/V and gate/up adapters share packed BF16 decode operands. Each original adapter's decode buffer is a slice of that storage. The graph groups the LoRA A projections and fuses the LoRA B expansion, scaling, and accumulation into each base projection output.

When Triton is available, BF16 paged decode fuses RoPE for Q and K. Qwen2 also fuses attention residual addition with RMSNorm and runs the other decode RMSNorms through the same kernel. The kernels preserve eager BF16 rounding and the FP32 reduction order used by CUDA RMSNorm. For Qwen2 projection inputs, the RMSNorm kernel writes BF16 directly after the FP32 calculation so the base and LoRA projections can reuse the same rounded activation.

On NVIDIA CUDA with Triton, reserved paged decode resolves the physical KV slot once per sequence in each decode step. Each layer writes its K and V tensors to those slots in a single kernel. The BF16 SwiGLU path fuses SiLU and the gate/up multiply while preserving the eager intermediate rounding.

See the [GRPO KV cache benchmarks](experiments/grpo_kv_cache.md) for throughput and peak allocation.

### Multi-epoch replay (offline GRPO)

Setting `grpo_num_epochs > 1` enables importance-sampled multi-epoch replay: the same rollout batch is used for multiple gradient update steps with IS ratio clipping. This improves sample efficiency at the cost of slightly stale advantage estimates.

```yaml
alignment:
  grpo_num_epochs: 4      # reuse each rollout for 4 gradient steps
  grpo_clip_eps: 0.2      # PPO-style IS ratio clipping range
```

### Generation parameters

```yaml
alignment:
  generation:
    max_new_tokens: 512
    temperature: 1.0
    top_p: 0.9
    top_k: 0          # 0 = disabled
    do_sample: true   # false = greedy
```

### Reference model CPU offload

Set `alignment.offload_ref_model: true` to keep the reference model on CPU between forward passes. Moves it to GPU only when computing reference log-probabilities. Useful for single-GPU GRPO where policy + reference model together exceed VRAM.

**Limitation:** incompatible with FSDP. If FSDP is active, the flag is ignored with a warning.

### Minimal GRPO config

```yaml
data:
  task_type: grpo
  datasets:
    - source: my-org/prompt-dataset
      prompt_column: prompt

alignment:
  grpo_group_size: 8
  grpo_beta: 0.1
  grpo_num_epochs: 1
  generation:
    max_new_tokens: 512
    temperature: 1.0
  reward_manager:
    num_workers: 4
    functions:
      - name: correctness
        type: rule_template
        weight: 1.0
        rule_template: configs/rewards/math_gsm8k.yaml
```

### GRPO config reference

| Field | Default | Description |
|---|---|---|
| `alignment.grpo_group_size` | `4` | Total completions per prompt (G) |
| `alignment.grpo_rollout_micro_group_size` | `1` | Parallel completions generated per chunk |
| `alignment.grpo_update_micro_batch_size` | `null` | Completions per GPU for reference scoring and policy backpropagation. Uses the rollout chunk size by default. |
| `alignment.grpo_use_preallocated_kv` | `false` | Enable preallocated dense KV. |
| `alignment.grpo_use_paged_rollout` | `false` | Enable paged KV during GRPO generation. |
| `alignment.grpo_paged_cuda_graph` | `false` | Replay native paged TileLang decode with CUDA Graph. |
| `alignment.grpo_beta` | `0.1` | KL penalty coefficient |
| `alignment.grpo_kl_log_ratio_clamp` | `10.0` | Symmetric bound on ref log-prob minus policy log-prob before exp. Must be positive and at most 88. |
| `alignment.grpo_kl_k3_clamp` | `10.0` | Symmetric per-token K3 bound before masking and summing. Accepts a positive finite number or null. |
| `alignment.grpo_eps` | `1e-8` | Advantage normalization ε |
| `alignment.grpo_num_epochs` | `1` | Gradient epochs per rollout (>1 = offline replay) |
| `alignment.grpo_clip_eps` | `0.2` | IS ratio clip range ε (0 = no clipping) |
| `alignment.offload_ref_model` | `false` | Keep reference model on CPU between passes |
| `alignment.generation.max_new_tokens` | `512` | Max tokens to generate |
| `alignment.generation.temperature` | `1.0` | Sampling temperature |
| `alignment.generation.top_p` | `0.9` | Nucleus sampling threshold |
| `alignment.generation.top_k` | `0` | Top-k cutoff (0 = disabled) |
| `alignment.generation.do_sample` | `true` | Stochastic sampling (false = greedy) |
| `alignment.reward_manager.*` | — | Reward function list and worker pool — see [reward_manager.md](reward_manager.md) |

The trainer clamps the log ratio z, computes K3 = exp(z) − z − 1, then clamps each token’s K3. Outside either bound the token contributes zero KL gradient. To reproduce the previous IronCore settings, set `grpo_kl_log_ratio_clamp` to 6 and `grpo_kl_k3_clamp` to null. These bounds are independent of the PPO ratio clip `grpo_clip_eps`.
