# Native Vision SFT

The native SFT path accepts one fixed-size RGB image per example. The patch grid is projected into the decoder embedding space. Learned row and column embeddings preserve the patch positions. Optional pooling reduces the projected grid before it enters the decoder.

The first experiment uses GPT-2 124M with rank-4 LoRA and a trainable Linear projector. Both runs use the same 16×16 input and 2×2 patch grid. The 16-token run adds 2×2 pooling. Its sequence budget is 48 tokens, compared with 96 for the 64-token run. This gives both runs the same 32-token text budget.

## Run the experiment

Generate the synthetic input and its manifest, then train and score with the same YAML.

```sh
python scripts/native_vision_experiment.py prepare \
  data/prepared/native-vision-sft-v1 data/manifests/native-vision-sft-v1.json
torchrun --standalone --nproc-per-node 1 -m ironcore train \
  --config configs/experiments/native-vision-gpt2.yaml
python scripts/native_vision_experiment.py score \
  configs/experiments/native-vision-gpt2.yaml native-vision-64.json
```

For 16 visual tokens, copy the YAML and set `model.vision.pool_size: 2`, `data.seq_length: 48`, and a separate `trainer.model_path`. To compare projector architectures at the same token count, set `model.vision.projector: mlp`.

Each NPZ split contains `pixel_values` as uint8 RGB in `[N, 3, H, W]` order and matching Unicode `prompts` and `responses` arrays. The loader tokenizes the two text fields separately, adds the Vision prefix and EOS, and masks the prefix and prompt in the SFT loss. The supplied evaluator scores color, cell and joint exact match on the held-out set, a recolored copy, and a blank-image control. It also checks initial text-only logits and logits after reloading the native checkpoint.

Vision SFT uses unpacked samples. The Vision forward path takes full sequences with KV cache disabled. Vision and LoRA weights are saved together in a full native checkpoint.

For two data-parallel ranks, keep `train_batch_size: 16`, set `micro_batch_size: 8` and `eval_batch_size: 8`, and use a fresh `trainer.model_path`. Launch with `torchrun --standalone --nproc-per-node 2` and keep TP and CP at 1. Each rank gets a distinct share of the shuffled training examples. Padding keeps the ranks synchronized when a split has an odd number of examples, and its labels are masked out of the loss and accuracy. Resume training with the original rank count and microbatch size. The `score` command loads the full checkpoint on one GPU.

## RTX 3090 single-GPU measurement

Each condition used FP32, seed 42, 1,200 synthetic training examples and 240 updates with microbatch 16. The 320 held-out questions have disjoint cell-and-shape groups. Accuracy comes from greedy answers to the original image.

| Visual tokens | Projector | Color | Cell | Joint | Blank image color | p95 batch latency | Peak allocated VRAM |
|---:|---|---:|---:|---:|---:|---:|---:|
| 16 | Linear | 137/320 | 16/320 | 11/320 | 72/320 | 29.8 ms | 981 MiB |
| 64 | Linear | 235/320 | 13/320 | 11/320 | 90/320 | 67.9 ms | 1280 MiB |
| 64 | 2-layer MLP | 178/320 | 24/320 | 16/320 | 75/320 | 69.7 ms | 1283 MiB |

The blank-image control zeros the pixels while retaining the visual prefix and prompt. Latency measures greedy output for batches of up to 16, including retrieving the generated token IDs. The reported memory is PyTorch peak allocated memory during inference.

The maximum absolute logit difference was zero for text-only parity and native checkpoint reload in all three conditions. A separate CPU test resumed a 4-step Vision training run from step 2 and recovered exactly the same final parameters as uninterrupted training. The focused test suite passed 97 tests.

## RTX 3090 Data Parallelism measurement

DP1 and DP2 each used a single seed, FP32, GPT-2 124M with rank-4 LoRA, 64 Visual Tokens, and 240 updates with a global batch of 16 images. They used the same train and holdout splits with different shuffled sample orders. Update timings exclude the first 20 updates and use the slowest rank each step. Peak allocation is the maximum PyTorch allocation across ranks during each run.

| Condition | Images/s | Median step | Peak allocation per GPU | Original image color | Original image cell | Original image joint |
|---|---:|---:|---:|---:|---:|---:|
| DP1 | 266.2 | 60.01 ms | 2,609.7 MiB | 235/320 | 13/320 | 11/320 |
| DP2 | 451.1 | 35.37 ms | 1,545.2 MiB | 225/320 | 20/320 | 14/320 |

Resuming DP2 from step 120 reproduced the loss at steps 121–240 and all 224 final checkpoint tensors, the optimizer state, and the scheduler state. The DP2 checkpoint also reloaded on one GPU with zero logit difference between loads. With the question unchanged, DP2 answered the color correctly on 240/320 recolored images and 75/320 blank images.

### RTX 3090 BF16 smoke test

Two RTX 3090s completed 12 Data Parallel updates in BF16 with FP32 parameters. The run saved checkpoints at steps 6 and 12 and reached a validation loss of 2.0878. The final checkpoint reloaded on a single RTX 3090 and completed held-out image generation. The FP32 measurements above use the full 240 updates.
