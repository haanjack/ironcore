# Hybrid MLA experiments

The reference models use four layers and a width of 32. They learn to recover a value associated with a marked key in synthetic sequences. The runner groups queries by distance to the answer so a schedule that helps local retrieval can be compared with the same schedule on distant clues.

| Layer in a schedule | Reference |
| --- | --- |
| M | Dense joint latent KV with decoupled RoPE |
| W | The same MLA restricted to a 16-token window |
| G | GQA with two KV heads |
| S | Causal Top-K token selection using an indexer trained on dense attention probabilities |
| P | Raw local window and older 4-token mean pools chosen by Top-K |
| H | Raw local window and all older 16-token mean pools |
| D | Gated delta update with channel-wise decay and FP32 state arithmetic |

The KDA-style layer uses a small triangular solve that matches a sequential delta update in the reference checks. The two pooling layers isolate compression rate and selection. They use a simple mean pool and the same joint latent KV as the dense reference. The sparse reference applies its choices through a dense SDPA mask.

## Choose a schedule under a cache budget

Run from the root of the checkout in a PyTorch environment. Expose one accelerator for GPU runs.

```sh
python3 scripts/experimental/mla_lab/experiment.py --check-only --output /tmp/mla-cpu.json
python3 scripts/experimental/mla_lab/experiment.py --device cuda --bf16 \
    --data-dir "$MLA_SYNTHETIC_DIR" --output "$MLA_OUTPUT_DIR/architecture.json"
```

The runner screens 15 configurations with the same training token budget. It estimates persistent state at context 128, including RoPE and indexer keys where used. The state estimate assumes an incremental implementation of the selected pattern. The small-model forward pass also materializes temporary tensors. Candidate selection uses a cap of 60% of dense rank-8 MLA state, then orders by distant exact match, answer NLL and estimated bytes on calibration. The three selected configurations and dense MLA train again with two new seeds. The holdout uses separate 64- and 128-token splits.

## Compare decode backends on the same input

```sh
python3 scripts/experimental/mla_lab/decode.py --output "$MLA_OUTPUT_DIR/decode.json"
```

The fixture uses BF16 queries and paged KV with 576 QK channels, 512 value channels and 64 tokens per page. A full-prefix single query uses the equivalent unmasked PyTorch call. Ragged batches and multiple queries use a length-aware mask. It tests batch sizes 1 and 4, contexts 256, 1,024 and 4,096, and queries of one or four tokens. The PyTorch path compares FP32 eager and individually selected SDPA backends. It measures Math both with a pre-gathered cache and with page gathering in the timed call. Reported timing uses GPU events and warmed-up execution. Allocator statistics track allocations visible to PyTorch.

For an additional backend in the same fixture, build [the pinned FlashMLA revision](https://github.com/deepseek-ai/FlashMLA/tree/4f38f29ef6793c228363e4af5be66d44e81167ba) and pass `--flashmla` on its SM90 Dense Decode target. This path uses the paged tensors directly and reuses the tile scheduler after warmup. The runner checks the device target before calling the extension.
