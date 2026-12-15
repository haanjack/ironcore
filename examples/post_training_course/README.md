# IronCore post training study

DeepLearning.AI의 post-training 코스를 주 과정으로 진행하고, CS336 Spring 2026으로 수식과 구현을 보충한다. 실습에는 IronCore의 기존 모델·trainer·생성 경로를 사용한다. 학습자의 출발점은 DeepSeek-V3이며, SFT·보상·policy gradient·GRPO는 순서대로 익힌다.

## 교재와 버전

- 주 과정: [Fine-tuning and Reinforcement Learning for LLMs](https://www.deeplearning.ai/courses/fine-tuning-and-reinforcement-learning-for-llms-intro-to-post-training). 공개 목차의 다섯 모듈을 따른다.
- 심화 교재: [CS336 Spring 2026](https://cs336.stanford.edu/), 특히 [A5 Alignment and Reasoning RL](https://github.com/stanford-cs336/assignment5-alignment/blob/main/cs336_spring2026_assignment5_alignment.pdf).
- 비교 자료: [CS336 Spring 2024](https://cs336.stanford.edu/spring2024/). [2024 A5](https://github.com/stanford-cs336/spring2024-assignment5-alignment/blob/master/cs336_spring2024_assignment5_alignment.pdf)의 구현 범위는 zero-shot 평가·SFT·DPO이다. 2026 A5의 reasoning RL 실습과 구분한다.

공개 목차와 CS336 자료는 2026-11-11에 확인했다. DeepLearning.AI 원본 실습 노트북은 아직 확보하지 않았다. 이 폴더의 시작 노트는 자체 준비 학습이며 공식 과제의 복제나 완료 기록이 아니다. 원본을 받은 뒤 모델·데이터·prompt·평가 조건을 대조해 각 실습을 옮긴다.

## 진행 순서

아래 실습과 산출물은 공개 모듈 주제를 IronCore에 연결한 학습 계획이다. 공식 노트북의 세부 요구 사항을 확인한 뒤 조정한다.

| 주 과정 | IronCore에서 할 실습 | CS336 보충 | 남길 결과 |
| --- | --- | --- | --- |
| 1. Post-Training Overview | 기반 모델과 조정 모델의 출력 비교; 학습과 생성의 구분 | A5의 평가 배경, 필요한 A1 기초 | 같은 질문에 대한 출력·오류 관찰 |
| 2. Core techniques in Fine-Tuning and RL | SFT mask·LoRA 확인, rollout·reward·advantage·GRPO 연결 | 2026 A5; DPO는 선택 보충 | 학습 대상 토큰, 보상과 advantage, 전후 평가 |
| 3. Evaluation as the North Star | 평가 문항 고정, 정답·형식·미완료·생성 길이 분리 | Evaluation 강의와 A5 | 평가 조건과 실패 사례 |
| 4. Data Driven Post-Training | 데이터 품질·중복·난이도·보상을 하나씩 바꾸어 비교 | A4와 A5 | 바꾼 조건과 그 영향 |
| 5. Production Considerations | 체크포인트 재개, 실행 비용과 품질 비교 | A2; 예산 문제는 A3 | 메모리·시간·품질과 사용 판단 |

각 실습은 개념 설명 → 결과 예측 → 코드 읽기 → 작은 실행 → 관찰 설명 순서로 한다. 먼저 답안을 작성한 뒤 설명과 관찰을 함께 검토한다. 실행 성공, 수식 구현의 정확성, 실제 과제 성능 향상은 각각 별도로 기록한다.

## 첫 학습

[01 Overview notebook](01_overview.ipynb)을 연다. 처음에는 GPU·모델 다운로드 없이 실행할 수 있다. Post-training에서 무엇을 바꾸는지, SFT와 RL이 어디서 학습 신호를 얻는지, IronCore의 trainer가 어떻게 선택되는지 확인한다.

실제 모델 출력 비교는 원본 Module 1 노트북을 받은 뒤 조건을 맞춰 진행한다. 원본은 저장소의 `.local/coursework/deeplearning-ai/`에 보관할 수 있다. `.local/`은 Git에서 제외된다. 플랫폼의 실습 파일 다운로드 기능으로 `.ipynb`와 함께 제공되는 helper·작은 데이터 파일을 보관한다.

## 코드 길잡이

| 질문 | 코드 |
| --- | --- |
| 어떤 학습기를 사용하는가? | [train.py](../../ironcore/train.py)의 `train()` |
| 언어 모델은 어떻게 구성되는가? | [language_model.py](../../ironcore/language_model.py)의 `LanguageModel` |
| SFT의 정답과 mask는 어떻게 처리되는가? | [collator.py](../../ironcore/dataloader/collator.py), [LanguageModelTrainer](../../ironcore/trainers/language_model_trainer.py), [training_utils.py](../../ironcore/training_utils.py) |
| 답안 생성과 채점은 어디서 하는가? | [GRPOTrainer](../../ironcore/trainers/grpo_trainer.py)의 `train_step()` |
| 보상에서 학습 신호를 어떻게 만드는가? | [grpo.py](../../ironcore/alignment/loss/grpo.py)의 `compute_advantages()`와 `grpo_loss()` |
| 목적함수 설정은 무엇인가? | [config_alignment.py](../../ironcore/config/config_alignment.py)의 `grpo_objective` |
| 이미 어떤 실험을 했는가? | [trainer study](../../reports/trainer-study/README.md), [GRPO 참조 대조](../../reports/trainer-study/16-grpo-trl-reference.md) |

## 실험할 때 지킬 조건

- 학습·GPU 실습은 [컨테이너 환경](../../CONTRIBUTING.md)에서 한다. 사용 중인 GPU 작업을 먼저 확인한다.
- 기반 가중치와 tokenizer를 명시하고, 실제 checkpoint가 로드됐는지 확인한다. 무작위 초기화 모델을 기반 모델로 비교하지 않는다.
- 학습 데이터와 평가 데이터를 구분한다. 평가 prompt·template·생성 예산·seed·모델 revision을 기록한다. 원본 조건을 바꾸면 변경 내역도 남긴다.
- GRPO를 공부하는 실험은 `alignment.grpo_objective: grpo`를 명시한다. 현재 기본값은 `gspo`이다.
- PPO 개념과 GRPO 실습은 구분한다. 현재 IronCore에 PPO trainer는 없다.
- MTP는 별도 확장 주제다. 현재 모델·설정 코드에서 DeepSeek-V3 방식의 MTP 구현은 확인되지 않았다.

## 현재 진행 상태

- 주 과정과 CS336 2026의 역할 정리 완료.
- 첫 개념·코드 탐색 노트 준비.
- 공식 노트북 대조, 모델 출력 비교, SFT·RL 학습은 아직 진행하지 않음.
