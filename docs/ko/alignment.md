# 정렬 (DPO 및 GRPO)

> 이 가이드는 정렬 훈련의 설정 및 실행 방법을 다룹니다. 손실 공식, 어드밴티지 계산, KL 추정기, 롤아웃 내부 구조는 [정렬 시스템 설계](design/alignment.md)를 참고하세요.

## DPO vs GRPO

| | DPO | GRPO |
|---|---|---|
| 훈련 중 생성 | 없음 | 있음 |
| 데이터 요구사항 | 사전 수집된 (선택, 거부) 쌍 | 프롬프트만 |
| 보상 소스 | 암묵적 (선호도 쌍) | 명시적 보상 함수 |
| 메모리 오버헤드 | 낮음 — 롤아웃 버퍼 없음 | 높음 — 롤아웃 버퍼 + 참조 모델 |
| 트레이너 | `DPOTrainer` | `GRPOTrainer` |

---

## DPO

`data.task_type: dpo`로 설정하고 `chosen`과 `rejected` 컬럼이 있는 선호도 데이터셋을 제공합니다.

### 주요 설정 결정

`concat_forward_passes: true` (기본값)는 선택 시퀀스와 거부 시퀀스를 단일 순전파로 실행해 TP all-gather를 하나 절약합니다. 디버깅이 아니면 그대로 두세요.

`dpo_label_smoothing`은 선호도 타겟에 ε 스무딩을 추가합니다. 표준 DPO 기본값은 `0.0`이며, 선호도 데이터에 노이즈가 많을 때 0.1–0.2가 도움이 될 수 있습니다.

`dpo_beta`는 손실이 참조 정책으로부터의 편차를 얼마나 강하게 패널티하는지 제어합니다. 일반적인 범위: 0.1–0.5.

### 최소 DPO 설정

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

### DPO 설정 레퍼런스

| 필드 | 기본값 | 설명 |
|---|---|---|
| `alignment.dpo_beta` | `0.5` | β — 선호도 강도 |
| `alignment.dpo_label_smoothing` | `0.0` | 레이블 스무딩 ε |
| `alignment.concat_forward_passes` | `true` | chosen+rejected 단일 순전파 |
| `alignment.metrics_interval` | `0` | N 스텝마다 추가 메트릭 기록 (0 = 매 스텝) |

---

## GRPO

`data.task_type: grpo`로 설정하고 프롬프트 데이터셋을 제공합니다. 트레이너가 완성을 생성하고, 보상 함수로 점수를 매기고, 정책을 훈련합니다.

### 롤아웃 설정

`grpo_group_size` (G)는 프롬프트당 샘플링하는 총 완성 수입니다. 어드밴티지는 그룹 상대적으로 계산됩니다 — 정규화 전에 프롬프트의 G개 완성이 모두 보여야 합니다. DP > 1일 때는 정규화 전 랭크 간에 보상이 all-gather됩니다.

`grpo_rollout_micro_group_size`는 스텝당 병렬로 생성할 완성 수를 제어합니다. 생성 중 피크 메모리를 줄이려면 낮게 설정하세요.

```yaml
alignment:
  grpo_group_size: 8                 # 프롬프트당 G개 완성
  grpo_rollout_micro_group_size: 2   # 한 번에 2개 생성
```

### 롤아웃 KV 캐시

GPU 한 장에서 롤아웃 청크 하나가 동시에 처리하는 완성 수는 `로컬 프롬프트 수 × grpo_rollout_micro_group_size`입니다. `grpo_group_size`는 롤아웃 마이크로 그룹 크기의 배수여야 합니다. `grpo_update_micro_batch_size`로 참조 점수 계산과 정책 업데이트의 배치 크기를 따로 정합니다. 이 값을 생략하면 롤아웃 청크 하나의 완성 수를 사용합니다.

| 롤아웃 KV 모드 | `alignment` 설정 | `model` 설정 |
|---|---|---|
| 이어 붙이는 dense KV (기본값) | 두 KV 플래그 모두 `false` | 별도 설정 없음 |
| 사전 할당 dense KV | `grpo_use_preallocated_kv: true` | 별도 설정 없음 |
| TileLang을 사용하는 paged KV | `grpo_use_paged_rollout: true` | `kv_cache.enabled: true`, `kv_cache.use_paged: true`, `kv_cache.paged_decode_backend: auto` |
| PyTorch를 사용하는 paged KV | `grpo_use_paged_rollout: true` | 위 paged 설정에서 `kv_cache.paged_decode_backend: torch` |

다음 예시는 한 청크에서 프롬프트당 완성 2개를 생성하고, 참조 점수 계산과 정책 업데이트에서는 GPU당 완성 4개씩 처리합니다.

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

사전 할당 dense KV의 용량은 패딩된 프롬프트 폭과 `max_new_tokens`에서 정해집니다. Paged KV는 청크 내에서 같은 프롬프트의 꽉 찬 페이지를 공유합니다. `kv_cache.max_seq_length`는 가장 긴 프롬프트와 생성 토큰 예산을 합한 길이 이상으로 설정하세요. 두 방식 모두 기존 정책 가중치를 사용합니다. Eager 실행에서는 업데이트 전에 캐시를 해제합니다. 두 KV 플래그 중 하나만 켤 수 있습니다. 명시적 KV 공유 레이아웃을 쓰는 Gemma 4는 기본 GRPO 모드를 사용합니다.

TileLang의 단일 토큰 디코드는 16토큰 페이지, 헤드 차원 64 또는 128, KV 헤드당 최대 16개의 쿼리 헤드를 지원합니다. CUDA SM 8.x에서는 FP16·BF16, SM 7.5에서는 FP16을 지원합니다. CUDA Docker 이미지에는 TileLang이 포함됩니다. 로컬 설치에서는 `pip install -e '.[tilelang]'`을 사용하세요. `auto` 모드에서 TileLang을 사용할 수 없거나 입력이 지원 범위를 벗어나면 PyTorch paged attention을 사용합니다.

`alignment.grpo_paged_cuda_graph: true`를 켜면 TP=1, CP=1인 native dense RoPE 정책의 paged TileLang decode를 CUDA Graph로 실행합니다. GPU 한 장이나 replicated DDP에서 사용할 수 있습니다. Trainer는 optimizer update 중에도 KV pool을 유지하고, 롤아웃마다 현재 weight로 prefill을 실행합니다. 배치 크기나 모델의 메모리 주소가 바뀌면 graph를 다시 capture합니다. 지원 조건을 벗어난 구성은 eager paged rollout으로 실행합니다. 학습 업데이트에 필요한 GPU 메모리 여유는 `model.kv_cache.gpu_memory_utilization`으로 조정합니다.

`model.precision: bfloat16`인 LoRA 학습에서 `trainer.parameter_precision: model`을 설정하면 frozen base를 BF16으로 저장해 replay 중 FP32 weight를 매번 cast하는 비용을 줄입니다. `peft.lora.parameter_precision: float32`를 설정하면 학습 대상 adapter는 FP32로 유지됩니다.

BF16 graph decode에서는 FP32 LoRA의 transpose layout을 BF16 buffer에 보관하고, optimizer step 직후 해당 buffer에 새 값을 복사합니다. Policy와 optimizer는 기존 FP32 parameter를 공유합니다. 추가 메모리는 buffer에 들어가는 LoRA weight 원소당 2바이트입니다.

Qwen2의 rank-32 Q/K/V와 gate/up adapter는 지원되는 구성에서 BF16 decode operand를 한 storage에 묶습니다. 각 adapter의 decode buffer는 이 storage의 slice입니다. Graph는 LoRA A projection을 묶고, LoRA B expansion부터 scaling과 base projection 출력 덧셈까지 한 kernel에서 처리합니다.

Triton을 사용할 수 있는 BF16 paged decode는 Q와 K의 RoPE를 한 kernel에서 처리합니다. Qwen2는 attention residual 덧셈과 RMSNorm을 합치고, decode의 다른 RMSNorm에도 같은 kernel을 사용합니다. 기존 eager의 BF16 반올림과 CUDA RMSNorm의 FP32 reduction 순서를 유지합니다. Qwen2의 projection 입력은 RMSNorm이 FP32 계산을 마친 뒤 BF16으로 바로 저장하므로 base와 LoRA가 같은 activation을 재사용합니다.

NVIDIA CUDA에서 Triton을 사용할 수 있으면 reserved paged decode는 스텝마다 각 sequence의 physical KV slot을 한 번 계산합니다. 각 layer는 K와 V를 해당 slot에 한 kernel로 기록합니다. BF16 SwiGLU는 eager의 중간 반올림을 유지하면서 SiLU와 gate/up 곱셈을 한 kernel로 처리합니다.

처리량과 피크 메모리는 [GRPO KV 캐시 벤치마크](../experiments/grpo_kv_cache.md)를 참고하세요.

### 멀티 에폭 리플레이 (오프라인 GRPO)

`grpo_num_epochs > 1`로 설정하면 중요도 샘플링된 멀티 에폭 리플레이가 활성화됩니다: 같은 롤아웃 배치가 IS 비율 클리핑과 함께 여러 그레이디언트 업데이트 스텝에 사용됩니다. 약간 오래된 어드밴티지 추정치를 대가로 샘플 효율이 향상됩니다.

```yaml
alignment:
  grpo_num_epochs: 4      # 각 롤아웃을 4번의 그레이디언트 스텝에 재사용
  grpo_clip_eps: 0.2      # PPO 스타일 IS 비율 클리핑 범위
```

### 생성 파라미터

```yaml
alignment:
  generation:
    max_new_tokens: 512
    temperature: 1.0
    top_p: 0.9
    top_k: 0          # 0 = 비활성화
    do_sample: true   # false = greedy
```

### 참조 모델 CPU 오프로드

`alignment.offload_ref_model: true`로 설정하면 참조 모델을 순전파 사이에 CPU에 유지합니다. 참조 로그 확률 계산 시에만 GPU로 이동합니다. 정책 + 참조 모델이 VRAM을 초과하는 단일 GPU GRPO에 유용합니다.

**제한:** FSDP와 호환되지 않습니다. FSDP가 활성화된 경우 경고와 함께 무시됩니다.

### 최소 GRPO 설정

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

### GRPO 설정 레퍼런스

| 필드 | 기본값 | 설명 |
|---|---|---|
| `alignment.grpo_group_size` | `4` | 프롬프트당 총 완성 수 (G) |
| `alignment.grpo_rollout_micro_group_size` | `1` | 청크당 병렬 생성 완성 수 |
| `alignment.grpo_update_micro_batch_size` | `null` | GPU당 참조 점수 계산과 정책 역전파에 사용하는 완성 수. 기본값은 생성 청크 크기와 같습니다. |
| `alignment.grpo_use_preallocated_kv` | `false` | 사전 할당 dense KV 사용 |
| `alignment.grpo_use_paged_rollout` | `false` | GRPO 생성에 paged KV 사용 |
| `alignment.grpo_paged_cuda_graph` | `false` | Native paged TileLang decode에 CUDA Graph 사용 |
| `alignment.grpo_beta` | `0.1` | KL 패널티 계수 |
| `alignment.grpo_kl_log_ratio_clamp` | `10.0` | exp 계산 전 ref log-prob와 policy log-prob 차이의 절댓값을 제한합니다. 0보다 크고 88 이하여야 합니다. |
| `alignment.grpo_kl_k3_clamp` | `10.0` | mask 적용과 합산에 앞서 token별 K3를 제한합니다. 양의 유한한 값이나 null을 사용합니다. |
| `alignment.grpo_eps` | `1e-8` | 어드밴티지 정규화 ε |
| `alignment.grpo_num_epochs` | `1` | 롤아웃당 그레이디언트 에폭 수 (>1 = 오프라인 리플레이) |
| `alignment.grpo_clip_eps` | `0.2` | IS 비율 클리핑 범위 ε (0 = 클리핑 없음) |
| `alignment.offload_ref_model` | `false` | 참조 모델을 패스 사이에 CPU에 유지 |
| `alignment.generation.max_new_tokens` | `512` | 최대 생성 토큰 수 |
| `alignment.generation.temperature` | `1.0` | 샘플링 온도 |
| `alignment.generation.top_p` | `0.9` | Nucleus 샘플링 임계값 |
| `alignment.generation.top_k` | `0` | Top-k 컷오프 (0 = 비활성화) |
| `alignment.generation.do_sample` | `true` | 확률적 샘플링 (false = greedy) |
| `alignment.reward_manager.*` | — | 보상 함수 목록 및 워커 풀 — [reward_manager.md](reward_manager.md) 참고 |

먼저 log ratio인 z를 제한하고 K3 = exp(z) − z − 1을 계산한 다음 token별 K3를 제한합니다. 어느 한쪽이라도 범위를 벗어나면 해당 token의 KL gradient는 0이 됩니다. 기존 IronCore 동작을 재현하려면 `grpo_kl_log_ratio_clamp`를 6으로, `grpo_kl_k3_clamp`를 null로 설정합니다. 두 설정은 PPO의 `grpo_clip_eps`와 독립적입니다.
