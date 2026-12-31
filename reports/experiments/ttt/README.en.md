# Can test-time training improve next-token prediction?

[한국어](README.md) · English

Suppose a Python file introduces its own naming conventions. If GPT-2 can already read the start of the file, does it help to learn from those tokens as well?

Here **test-time training (TTT)** means briefly updating a model while processing a new input. IronCore kept GPT-2's base weights frozen and updated only its low-rank adapters (LoRA). Each token in the observed prefix supplied a training target for the preceding position. The adapter was reset between files. This uses the idea behind [dynamic evaluation](https://arxiv.org/abs/1709.07432). GPT-2 kept its Transformer architecture throughout. [TTT-Linear and TTT-MLP](https://arxiv.org/abs/2407.04620) instead implement learning inside a recurrent layer and were outside this study.

**The extra benefit was clearer in Python.** With a 256-token starting context, four updates reduced perplexity on all 48 files relative to frozen GPT-2. Against a reusable adapter, top-1 accuracy improved on 17 of 24 Python files and 10 of 24 documentation files.

## What the comparisons tell us

The frozen model reads the same context as the adapted model. An adapter trained on another file tests how much improvement comes from shared conventions. A reusable adapter tests whether it is worth training again for every file.

Perplexity (PPL) is the exponential of the mean negative log likelihood across the 128 scored tokens per file, pooled within each corpus. Lower values mean the model assigned higher probability to the observed continuation on average.

| Corpus | Starting tokens | Frozen | Same file, 1 step | Other file, 4 steps | Shared LoRA | Same file, 4 steps |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| English docs | 256 | 36.30 | 34.45 | 30.72 | 29.85 | **28.40** |
| Python | 256 | 8.62 | 7.81 | 6.55 | 6.68 | **6.27** |
| English docs | 32 | 55.86 | 54.11 | 48.48 | 47.92 | **45.74** |
| Python | 32 | 12.99 | 12.06 | 10.28 | 10.46 | **9.92** |

With all 256 prefix tokens visible, the four-step results were as follows.

| Corpus | PPL reduction vs frozen | PPL reduction vs shared | Lower PPL than shared | Top-1 accuracy (frozen → shared → per-file) |
| --- | ---: | ---: | ---: | ---: |
| English docs | 21.75% | 4.84% | 18/24 | 45.05% → 45.48% → 45.77% |
| Python | 27.24% | 6.13% | 20/24 | 62.66% → 65.30% → 66.96% |

The same-file adapter beat four updates on a different file on 19 documents and 18 Python files by PPL. Individual files could still regress. On `docs/reference/offload.md`, per-file PPL was 7.77% higher than with shared LoRA. In both corpora, four updates with 32 tokens visible at the start of scoring fell short of frozen GPT-2 with all 256 visible.

## Cost and limitations

Four updates added a median 4.58 seconds per document and 4.49 seconds per Python file. One update took about 1.15 seconds for either corpus. A frozen forward pass scoring the continuation with a 256-token prefix took 0.82 and 0.79 seconds respectively. These are wall times on a shared CPU with concurrent jobs. GPU cost and autoregressive generation latency remain unmeasured.

This pilot used one repository, one small model, one initialization seed and one set of support files per corpus. Token accuracy includes whitespace and indentation. To assess usefulness for code completion, compare against shared LoRA on other repositories and measure tests passed and latency per request.

## Protocol

1. Sort repository-relative paths by their SHA-256 digest. Use the first 24 eligible files in each corpus for evaluation and the next four for the shared adapter. Each file must contain at least 448 tokens.
2. Skip tokens `[0, 64)`. Train on next-token prediction within `[64, 320)`, giving 255 labels per step. Measure after one and four passes over the same prefix. Start each fit with a fresh AdamW optimizer and the same initial adapter.
3. Score only `[320, 448)` with gradients and KV caching disabled. The last prefix token predicts the first held-out token. Each subsequent prediction sees the preceding ground-truth tokens. Start with either the entire prefix or its last 32 tokens, `[288, 320)`. The context grows during teacher forcing. Adaptation has access to all 256 tokens in both cases.
4. For the other-file control, fit on the preceding file in the same corpus, wrapping at the start. For shared LoRA, fit once with one update on each of the four additional files, then reuse that adapter across all 24 targets.
5. Use [GPT-2 124M](https://huggingface.co/openai-community/gpt2/tree/607a30d783dfa663caf39e06633721c8d4cfcd7e) with rank 12, alpha 24 LoRA on Q, V and the MLP up and down projections in all 12 layers. Train 1,548,288 parameters with AdamW, learning rate 0.0005, zero weight decay and gradient clipping at 1.0. Use CPU FP32, two threads per worker and seed 11.

## Check the numbers

Frozen IronCore and Hugging Face GPT-2 mean negative log likelihood differed by less than 0.000001 on the first file of each corpus at both context lengths. The largest difference in logits at the prefix boundary with and without later tokens present was below 0.00012. No complete 128-token evaluation suffix occurred in a training prefix within its corpus. Shorter spans can recur.

From the repository root, run the [standard-library checker](verify.py) to recompute PPL, top-1 accuracy, file win counts and median timings from the recorded scores and compare them with the [summary](summary.json).

```sh
python3 reports/experiments/ttt/verify.py
```

[Model and runtime](design.json) · [Docs](docs.json) · [Python](code.json) · [Shared docs adapter](docs-shared.json) · [Shared Python adapter](code-shared.json)

The two corpora ran separately. The shared baseline was added after inspecting pilot results. The measurement checkout used a different documentation layout and some source files differ from main. Repeating training exactly requires the original inputs matching the recorded hashes. The checker verifies the saved measurements independently of those inputs.
