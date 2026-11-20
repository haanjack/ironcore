# W7900 verification on 2026 11 20

Some checks still fail. The controlled pretraining, SFT, DPO and token GRPO trainer checks passed on one AMD Radeon Pro W7900. This record covers the existing dirty working tree at commit `8e1b220a95e5f1d0d126a937c1dd9eb76f0b1f96`.

## Results

| Check | Result |
| --- | --- |
| Python syntax | 419 files; no syntax errors |
| Ruff lint and formatting | Passed; formatting checked 380 files |
| Basic CLI config check | Passed |
| CPU suite | 1111 passed, 0 failed, 0 errors, 75 skipped; 295 deselected |
| W7900 file sweep with retries | 598 passed, 9 failed, 0 errors, 32 skipped across 54 files |
| Controlled W7900 trainers | 13 checks passed: four accumulation comparisons, eight exact checkpoint-resume comparisons, one online token GRPO check |
| Course notebook | Three standard-library code cells executed successfully |

GPU counts use the latest attempt for each file. CPU and GPU counts cover different selections and are not added together.

## Remaining failures

| File | Process status | Test counts |
| --- | --- | --- |
| `tests/integration/optimizer/test_optimizer.py` | failed | {'passed': 0, 'failed': 5, 'errors': 0, 'skipped': 0} |
| `tests/integration/test_grpo_smoke.py` | failed | {'passed': 1, 'failed': 1, 'errors': 0, 'skipped': 0} |
| `tests/unit/models/test_frozen_rmsnorm.py` | failed | {'passed': 16, 'failed': 1, 'errors': 0, 'skipped': 0} |
| `tests/unit/test_fable_regression.py` | failed | {'passed': 26, 'failed': 2, 'errors': 0, 'skipped': 0} |

The optimizer integration fixture in `tests/integration/optimizer/test_optimizer.py` returns a training iterator whose first `__next__` immediately raises `StopIteration`. The trainer now preloads batches before invoking the mock forward function. These failures occur before the optimizer update. Correctness checks that exercised the real trainers used nonempty fixtures and passed.

The two GPU checkpoint lifecycle regressions in `tests/unit/test_fable_regression.py` call `save_checkpoint()` without initializing the global logger state. Both stop in `get_logger()` before checkpoint serialization. The independent real-trainer checkpoint-resume checks passed.

The paged single-GPU GRPO smoke rejects a padded prompt batch with `Padded GRPO prompts currently require batched rollout (grpo_use_paged_rollout=False)`. Its fixture requests paged rollout on that unsupported batch layout. The ordinary batched GRPO smoke passed after allowing tokenizer downloads. The current paged path does not support this input contract.

The Granite MoE fused RMSNorm case with BF16 inputs of shape 1024 by 1024 fails its exact gradient equality assertion against Transformers. The separate diagnostic reports output equality as `True`, gradient equality as `False`, 11 differing gradients out of 1048576, maximum absolute difference 0.0009765625, and relative L2 difference 9.18883516e-06. Finite gradients: `True`. This observation does not establish a change in model quality.

## Execution conditions

The CPU run used Python 3.12.3 and PyTorch 2.15.0a0+875d815502.nv26.10 in `ironcore:cuda`, with no GPU exposed. The AMD run used Python 3.14.10, PyTorch 2.11.0+rocm7.2, HIP 7.2.26015 and gfx1100. Only `/dev/kfd` and `/dev/dri/renderD128` were exposed, with `ROCR_VISIBLE_DEVICES=GPU-9c494adf2ccf34b5`.

The available ROCm service image was extended with the repository runtime/test requirements. `build-essential` was added for Triton compilation. The inherited `HF_HUB_OFFLINE=1` and `TRANSFORMERS_OFFLINE=1` settings were overridden to zero for retries requiring public tokenizer files. The compiler-equipped image is `ironcore-verify:rocm-20261120-compiler`.

The initial CPU run lacked tokenizer cache files and used a read-only output location. Its failures cleared in the writable snapshot with a prepared tokenizer cache. The first combined GPU process aborted in the ROCm runtime; subsequent checks ran each file in a fresh process. Initial compiler/tokenizer failures and all attempts remain in the raw logs.

`scripts/validate_trainers.py` unconditionally requires two GPUs in its outer driver. The single-GPU validation reused its unmodified workers, local tokenizer fixture and tensor comparisons through an external audit driver. It used the CS336 architecture fixture, FP32, four updates, `full` and `accum` cases, and explicit token GRPO. The online GRPO check ran two updates. Checkpoint-resume comparisons require exactly equal final tensors and resumed loss sequences.

## Scope and backup

- Single W7900; multi-GPU tests were excluded.
- HF Hub marked tests and large opt-in e2e workloads were excluded.
- FlashAttention extension and optional PEFT reference were unavailable; skips remain recorded.
- Tiny controlled trainer fixtures validate execution and numerical contracts; reasoning quality on real tasks was not measured.
- The available ROCm verification image uses Python 3.14 and PyTorch 2.11; the default repository ROCm base image was not rebuilt.

Source files were not changed. All 2856 backed-up files matched their original hashes after the verification work. The backup contains tracked and non-ignored untracked files, binary Git patches, a file manifest, and a verified Git history bundle. Ignored model weights, datasets and caches are outside this code backup.

- [Machine-readable summary](summary.json)
- [Trainer comparisons](trainer-validation.json)
- [RMSNorm diagnostic](rmsnorm-diagnostic.json)
- [Backup manifest](../../../.local/backups/before-w7900-verification-20261120-100049+0900/manifest.json)
- [Raw verification files](../../../.local/verification/w7900-20261120-100049/)

The raw directory includes exact commands, environment versions, per-file JUnit XML, logs, image build recipes and the external audit drivers. Logs for remaining failures are copied into this report's `failures/` directory.
