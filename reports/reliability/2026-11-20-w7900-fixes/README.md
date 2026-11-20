# W7900 단일 GPU 검증 및 수정 — 2026-11-20

W7900 1장으로 실행할 수 있는 기본 테스트, 선택적 FlashAttention/PEFT, 실제 트레이너를 검사하고 발견한 실패를 수정했다. 최신 전체 GPU 실행은 **1,522 passed, 0 failed**다. 기존 사용자 변경을 보존했다.

## 결과

| 검증 | 결과 | 근거 |
|---|---:|---|
| GPU 전체, HF Hub 제외 | 1,522 passed / 4 skipped | [JUnit](final-gpu-offline.xml) |
| CPU 전체, GPU·HF Hub 제외 | 1,232 passed / 65 skipped | [JUnit](final-cpu-offline.xml) |
| 실제 HF Hub 다운로드·가중치 매핑 | 40 passed | [개별 결과](hf-results.json) |
| 공식 `ironcore:rocm` 핵심 경로 | 87 passed | [JUnit](official-rocm-smoke.xml) |
| 최종 Flash AMP·HF RoPE 비교 | 29 passed | [JUnit](flash-amp-final.xml) |
| 실제 트레이너 비교 | 49 checks passed | 아래 실험 JSON |
| 예제 CLI `--help` | 8 passed | [결과](examples-check.json) |
| 입문 노트북 코드 셀 | 3 passed | [결과](notebook-check.json) |
| Ruff check / 변경 파일 format | passed | [check](ruff-final.log), [format](format-final.log) |

GPU/CPU 전체 실행에는 프로파일러도 포함했다. GPU·CPU 통과 개수는 서로 중복되므로 합산하지 않는다. 각각의 전체 실행은 별도로 10개 subtest도 통과했다. CPU 전체 실행 이후 수정한 HF RoPE 생성자 호출은 별도 [CPU 검사 27개](rotary-cpu-final.xml)와 최종 GPU 검사 29개에서 재확인했다.

HF Hub 40개는 앞선 온라인 전체 실행의 개별 성공 결과를 추출했다. 그 실행의 다른 실패 6개는 Flash AMP 2개와 이후 고친 cache test double 4개이며, 최신 전체 GPU 실행에서 모두 통과했다. 네트워크 다운로드를 마지막 실행마다 반복하지 않도록 분리했다. 초기 실패 로그를 성공으로 재분류한 것은 아니다.

## 수정한 동작

- **ROCm RMSNorm:** ATen의 증가 방향 warp reduction과 correctly rounded rsqrt를 맞췄다. 기존 오차 기준을 완화하지 않았으며 Granite BF16 출력·입력 기울기의 정확 일치와 큰 FP32 activation 부재를 검사했다. FP64는 행별 rsqrt 통계 하나에만 사용한다.
- **FlashAttention AMP:** FP32 master bias 때문에 승격된 Q/K/V를 외부 Flash op 호출 직전에 autocast dtype으로 맞춘다. FP32 실행은 SDPA를 사용한다. 독립 SDPA 기준의 출력·입력 기울기와 실제 기본/페이징 GRPO 학습을 검사했다.
- **Paged GRPO:** 서로 다른 길이의 패딩 프롬프트를 지원하고 마스크·위치를 보존한다. 캐시 용량/점유 상태를 확인하고, 생성 중 예외가 나도 자신이 할당한 공유 블록을 해제한다. 생성 시 저장한 토큰 로그 확률과 학습 재채점 결과를 비교했다.
- **KV cache:** batched decode의 고급 인덱스 대입에 캐시 dtype을 명시한다. FP32 키/BF16 값과 BF16·FP16 캐시 조합을 검사했다.
- **생성·내보내기:** 단독 호출에 필요한 실행 상태를 준비하고 호출자 상태를 보존한다. 체크포인트가 없으면 오류를 내며 native 루트/`step_N`과 HF 로딩을 지원한다. Native가 있으면 원래 HF 모델을 다시 다운로드하지 않는다. 실제 2-step 학습 → 저장 → 생성 → safetensors 내보내기 → HF 재로딩에서 모든 가중치가 정확히 일치했다.
- **Safetensors:** 전치 view와 저장 공간을 공유하는 가중치를 독립적인 contiguous CPU tensor로 저장한다. 단일 파일·분할 파일을 검사했다.
- **검증 도구:** PyTorch의 실제 가시 GPU 개수로 AMD도 인식한다. `full,accum`은 GPU 1개로 실행한다. 다중 데이터 워커의 표본 스트림을 배치 크기와 독립적으로 만들어 같은 데이터를 비교한다.
- **테스트·예제:** 소진되던 optimizer fixture, 불완전한 checkpoint config, 프로세스 간 전달할 수 없던 tokenizer, CPU 장치 선택, 분산 그룹 누수를 고쳤다. Gemma 전문가 누적 oracle은 동일한 SDPA math backend를 사용하며 정확 일치 기준을 유지한다. 오래된 RoPE 생성자 때문에 조용히 건너뛰던 비교를 복구했다. 없어진 설정 로더를 import하던 예제 4개는 현재 공개 API를 사용한다.

이전 9개 실패만 확인하고 끝내지 않고, 더 넓은 실행에서 나온 오류와 선택적 backend 실패까지 다시 검사했다. 테스트 fixture 수정과 실제 학습 코드 수정을 위에서 구분했다.

## 실제 트레이너 실험

| 조합 | 검사 | 상세 |
|---|---:|---|
| CS336 / FP32 / token GRPO | 13 | [JSON](trainers-fp32.json) |
| CS336 / BF16 / token GRPO | 13 | [JSON](trainers-bf16.json) |
| MoE batched + idle experts + auxiliary loss + chunked/recomputed CE | 13 | [JSON](trainers-moe-chunked.json) |
| BF16 + stateful data + worker 2개 / pretrain·SFT·GRPO | 10 | [JSON](trainers-stateful-bf16-canonical.json) |

합계는 배치 동등성 비교 15개, 정확한 저장 재개 30개, 실제 온라인 GRPO 4개다. 저장 재개 비교 30개의 최종 가중치 최대 절대 오차는 모두 **0.0**이다. DPO의 stateful fixture는 도구가 지원하지 않아 해당 조합에 포함하지 않았다. DPO 자체는 FP32·BF16·MoE 행에서 실행했다. 작은 로컬 모델·통제된 데이터의 수치 검증이며, 실제 코퍼스의 수렴이나 수학 문제 정확도를 검증한 결과는 아니다.

## 시간·메모리

약 30.5M 파라미터 Granite MoE의 실제 `LanguageModelTrainer` LoRA를 batch 2, seq 512, BF16, routed experts 2/top-1, layer 2로 측정했다. 같은 입력과 설정을 사용하고 warmup 이후 10개 step의 중앙값을 비교했다. 다른 검증 GPU 작업이 끝난 뒤 실행했다.

| 항목 | 수정 전 | 수정 후 |
|---|---:|---:|
| 실제 LoRA step | 14.627 ms | 14.676 ms |
| GPU peak allocated | 253,408,256 bytes | 253,425,152 bytes |
| `MFUCalculator` dense 6N 환산 | 7.519 TFLOPS/s | 7.495 TFLOPS/s |
| 유효 BF16 FlashAttention forward+backward | 0.795 ms | 0.784 ms |
| FlashAttention 추가 peak | 2,688,512 bytes | 2,688,512 bytes |

학습 peak 차이는 16,896 bytes다. RMSNorm의 새 행별 FP64 통계는 activation 전체를 FP32로 저장하지 않는다. 정확도 수정을 속도 개선으로 주장하지 않는다. GPU clock을 고정하지 않았고 공유 호스트의 짧은 측정이라 소수 % 차이는 신중히 해석해야 한다. 6N 환산은 동일 설정 비교용 근사이며, frozen LoRA의 실제 연산량이나 하드웨어 peak 대비 MFU 비율이 아니다. 상세 row kernel 시간·원시 표본·바이트별 breakdown은 [RMSNorm 측정](norm-benchmark-precise.json), [Attention 측정](attention-benchmark.json)에 있다. 단독 row kernel 시간에는 Python dispatch 간의 GPU idle도 포함될 수 있다.

## 환경·재현

- GPU: Radeon Pro W7900, `gfx1100`, 보이는 GPU 1개. `/dev/kfd`, `/dev/dri/renderD128`, UUID mask로 한 장만 전달했다.
- 주 검증: Python 3.14.10 / PyTorch 2.11.0+ROCm 7.2 / Triton 3.9.0 / FlashAttention 2.8.4 / Transformers 5.22.2 / PEFT 0.22.0. [정확한 버전](environment-final.json), [FlashAttention commit](flash-attention-commit.txt).
- 공식 빌드도 `ARCH=rocm bash scripts/docker/build.sh`로 성공했다. `ironcore:rocm`은 Python 3.12 / PyTorch 2.10.0+ROCm 7.2.4이며 FlashAttention은 기본 제공하지 않는다. 선택적 Flash 검증에는 SDK를 포함한 별도 검증 이미지를 사용했다. AMD Triton backend 설치는 [upstream ROCm 안내](https://github.com/Dao-AILab/flash-attention#amd-rocm-support)를 참고했다.
- 호스트에 torch/flash-attn을 설치하지 않았다. 원시 로그·명령·체크포인트는 `.local/verification/w7900-fixes-20261120/`에 남겼다. 실패한 중간 시도도 보존했다.

현재 호스트의 준비된 검증 이미지로 전체 단일 GPU 검사를 다시 실행하려면:

```bash
docker run --rm --device /dev/kfd --device /dev/dri/renderD128 \
  -e ROCR_VISIBLE_DEVICES=GPU-9c494adf2ccf34b5 \
  -e OMP_NUM_THREADS=2 -e MKL_NUM_THREADS=2 --shm-size 2g \
  -v "$PWD:/workspace" -w /workspace --entrypoint python3 \
  ironcore-verify:w7900-flash-20261120 -m pytest tests \
  -m 'not mp and not e2e and not hf_hub' \
  -o 'addopts=-v --tb=short --strict-markers --ignore=tests/multi_gpu/'
```

`hf_hub` 마커 제외는 네트워크 차단을 뜻하지 않는다. GRPO 예제의 tokenizer 등은 첫 실행 때 다운로드될 수 있다.

실제 trainer 비교는 위 컨테이너 안에서 실행하며, 결과를 호스트에 남기도록 workspace 아래 경로를 사용한다:

```bash
python scripts/validate_trainers.py --device cuda --cases full,accum \
  --architecture cs336 --steps 4 --precision bfloat16 \
  --tasks pretrain,sft,dpo,grpo --grpo-objective grpo \
  --output /workspace/.local/new-trainer-validation
```

두 번째 명령도 GPU 컨테이너 내부에서 실행하고, output은 새 디렉터리를 사용한다. 각 원래 Docker 명령은 [summary.json](summary.json)에 기록되어 있다. 실제 실행 당시의 writable snapshot mount 경로를 포함하므로 다른 호스트에서는 경로를 바꿔야 한다.

## 백업과 범위

수정 전 백업: `/home/hanjack/ironcore/ironcore/.local/backups/before-single-gpu-fixes-20261120-103327+0900`. 작업 트리 아카이브의 **2,860개 파일**을 manifest hash와 대조했고 Git bundle은 완전한 history임을 다시 검증했다. 기존에 삭제되어 있던 경로도 그대로 보존했다. [백업 artifact 해시](backup-artifact-hashes.json), [bundle 검사](bundle-verify.log), [수정 파일 해시 및 보존 감사](source-audit.json), [이번 작업만의 patch](fixes-only.patch).

- GPU 2개 이상이 필요한 TP/DP/EP/CP/FSDP의 실제 분산 동작은 검증하지 않았다. 전체 실행의 skip 4개는 TP=2 검사 3개와 구현 내용이 비어 있는 FSDP placeholder 1개다.
- 13B full offload는 실행 전 RAM 검사에서 제외했다. 당시 가용 약 54.3 GiB, 요구 약 92 GiB였다. [명시적인 skip 근거](offload-13b-capacity.xml). 작은 모델의 optimizer/weight/activation offload 조합들은 전체 검사에 포함했다.
- 실제 외부 유료/API reward backend는 실행하지 않았다.
- DeepLearning.AI 공식 과제 노트북은 아직 확보하지 않았다. 자체 입문 노트북의 실행은 공식 과제 완료를 의미하지 않는다.

## 게시 경로

원격에는 추론 가이드 설명을 기존 `docs/inference.md`, `docs/ko/inference.md`에 반영했다. 로컬에서 진행 중이던 문서 재배치는 보존했다. 따라서 `source-audit.json`과 원시 patch의 `docs/guides/.../inference.md`는 검증 당시 작업 트리 경로이며, 이번 커밋의 문서 위치와 다르다.
