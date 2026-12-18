# EXP21의 YaRN 전환과 복구

새 학습은 [학습 가이드](README.md)를 따르세요. 여기서는 동일한 공개 코드로 만든 Linear PI 실행을 4K에서 YaRN으로 이관하거나, 저장된 단계 진입점에서 학습을 재개하는 방법을 설명합니다.

## 보존하는 상태와 바꾸는 계산

모델의 FP32 가중치, Tied 관계, μP 설정, Adam의 moment·step, scheduler 위치,
Python·NumPy·Torch·CUDA RNG, 데이터 cursor, validation 상태를 그대로 이관합니다.
4K의 RoPE는 기존 factor-one 구현을 그대로 호출합니다. 남은 4K 학습의 계산과 LR를
유지하며 token counter를 0으로 돌리지 않습니다.

| 단계 | 요청 예산 | Position 방식 | 기준 길이 | YaRN factor | Q·K 각각의 magnitude |
|---|---:|---|---:|---:|---:|
| base4k | 77B | 기존 RoPE, 변경 없음 | 4,096 | 1 | 1 |
| extend8k | 4B | YaRN | 4,096 | 2 | 약 1.069315 |
| extend16k | 6B | YaRN | 4,096 | 4 | 약 1.138629 |
| extend32k | 13B | YaRN | 4,096 | 8 | 약 1.207944 |

Theta는 **10,000**, `beta_fast=32`, `beta_slow=1`을 사용합니다. 고주파 대역은 원래
주파수를 유지하고, 저주파 대역은 factor에 따라 보간하며, 사이 대역은 선형으로
섞습니다. 단계마다 원래 theta와 4K 기준에서 다시 계산하므로 factor가 누적되지 않습니다.
Magnitude는 `m(s) = 1 + 0.1 ln(s)`로 cos/sin에 적용합니다. Q와 K 모두에 적용하므로
실제 QK score의 temperature 계수는 `m(s)²`입니다.
[YaRN 논문 §3.2–3.3](https://arxiv.org/html/2309.00071v3)과
[Transformers의 YaRN 주파수·magnitude 계산](https://github.com/huggingface/transformers/blob/main/src/transformers/modeling_rope_utils.py)을 참고했습니다.

**프로젝트의 sink 결합 정책**은 `scale-real-qk-only`입니다. YaRN magnitude는 실제 QK
score에 적용하며, 별도 learnable sink logit에는 곱하지 않습니다. 이는 본 모델에 추가한
정책이며 원 논문이 sink 결합까지 검증했다는 의미는 아닙니다. 기존 FP32 LSE gate와
sink gradient를 유지하며, 확대된 QK와 그대로인 sink를 하나의 softmax에 넣은 독립
계산과 비교합니다. Local·Global block 모두 같은 stage의 YaRN을 사용하고,
local mask는 실제 위치 기준 **2,048 tokens**를 유지합니다. 확장 단계의 short 4K
표본도 해당 stage의 YaRN을 사용합니다.

총 **99,999,547,392 targets / 95,367 updates**, effective batch **1,048,576 targets**,
long/short **75/25**, 기존 LR schedule, 4K/8K/16K checkpointing OFF·32K ON을 유지합니다.
4K 마지막 update는 **73,432**, 첫 YaRN 8K update는 **73,433**입니다. 정기 checkpoint는
256 updates마다 최근 다섯 개이며, 정상 중단과 단계 경계에서도 저장합니다.
**8K·16K·32K 진입점의 full checkpoint는 별도 보존하여 자동 삭제하지 않습니다.**

## 단계 진입점의 full checkpoint 보존

별도 옵션 없이 YaRN 실행에서 적용합니다. 이전 단계의 마지막 update와 평가를 마친 뒤,
다음 단계의 첫 update를 진행하기 전에 모델·Adam·scheduler 위치·모든 RNG·데이터 cursor를
포함한 full checkpoint를 남깁니다. 보존된 상태에서 다음 단계의 RoPE/YaRN과 LR를 적용합니다.

기본 run인 `training/runs/exp21_100b_32k_yarn` 아래 다음 경로를 사용합니다.

| 진입 단계 | 저장된 global step | 다음 update | full checkpoint 경로 |
|---|---:|---:|---|
| extend8k | 73,432 | 73,433 | `checkpoints/stages/extend8k/checkpoint.pt` |
| extend16k | 77,247 | 77,248 | `checkpoints/stages/extend16k/checkpoint.pt` |
| extend32k | 82,969 | 82,970 | `checkpoints/stages/extend32k/checkpoint.pt` |

일반 `checkpoints/step-*.pt`는 최근 다섯 개만 유지하고, 위 세 개는 보관 개수에서 제외합니다.
각 파일 옆 `checkpoint.json`에 step·진입 단계·run identity·크기·SHA-256을 기록합니다.
보관 정책과 실제 실행 코드 hash는 run의 `stage-checkpoint-policy.json`에 남깁니다.
이미 존재하는 진입점은 덮어쓰지 않습니다. BF16 `exports/<stage>/`도 기존처럼 별도로 유지합니다.
최초 4K의 학습 전 step 0은 이 보존 대상에 포함하지 않습니다.

정기 checkpoint와 같은 파일시스템에서는 hard link로 보존해 초기 디스크 공간을 공유합니다.
정기 파일이 삭제되어도 진입점 파일은 남으며, 이후 일반 파일을 다시 저장해도 보존된 파일은
바뀌지 않습니다. Hard link를 지원하지 않으면 원자적으로 복사합니다. 장기적으로는 일반
다섯 개에 더해 **최대 세 개의 full checkpoint 분량**을 보관하게 됩니다.

저장 도중 중단되어도 단계 경계의 정기 checkpoint에서 재개하면서 보존을 완료합니다.
재개 시 소스 해시와 실행 설정을 검사합니다. 호환 목록에 등록된 코드 전환에서도 저장된 계획과 데이터가 완전히 일치해야 합니다. 다른 저장소에서 생성된 체크포인트의 호환성을 가정하지 마세요.

### 보존된 진입점에서 별도 실행으로 재개하기

예를 들어 8K 진입점으로 돌아가려면 기존 run을 덮어쓰지 않고 **새 출력 폴더**를 지정합니다.
원래 모델과 Adam·LR 진행 위치·RNG·데이터 순서를 복원하며 준비된 데이터 순서를 재사용합니다.
`restore-stage`는 CPU에서 처리하고 학습을 시작하지 않습니다.

```bash
bash scripts/run_pretraining_yarn_ngc.sh restore-stage \
  --source-run training/runs/exp21_100b_32k_yarn \
  --stage extend8k \
  --output-dir training/runs/exp21_yarn_from8k

bash scripts/run_pretraining_yarn_ngc.sh train --resume --wandb \
  --output-dir training/runs/exp21_yarn_from8k \
  --wandb-name pretraining_exp21_yarn_from8k
```

`--stage`는 `extend8k`, `extend16k`, `extend32k`를 지원합니다. Checksum과 설정을 검증하고,
선택한 step까지의 유효한 metrics를 새 run으로 복사합니다. 원본의 checkpoint·export·로그는
수정하지 않으며 기존 출력 폴더로의 복원도 거부합니다. 새 실행은 원래 레시피를 정확히
이어가는 경로이며, 다른 하이퍼파라미터나 확장 방식으로 변경하는 이관 기능은 포함하지 않습니다.

## 학습 서버에서 전환하기

현재 학습 터미널에서 **Ctrl+C를 한 번** 누르고, 현재 optimizer update의 완료와
`main checkpoint committed` 출력 및 프로세스 종료를 기다립니다. 마지막에 평가와
저장을 하므로 바로 종료되지 않을 수 있습니다. 강제 종료 대신 이 경로를 사용하면
중단 요청 시점에 진행 중이던 전체 update까지 보존합니다.

새 코드를 학습 서버에 반영한 뒤 프로젝트 루트에서 실행합니다. 기존 NGC Torch를
그대로 쓰는 `.venv`를 사용하며 추가 패키지를 설치하거나 Torch를 교체하지 않습니다.

```bash
# 선택 사항: 원본과 설정이 맞는지 검사하며 출력 폴더는 만들지 않습니다.
bash scripts/run_pretraining_yarn_ngc.sh migrate \
  --source-run training/runs/exp21_100b_32k --dry-run

# 원본은 보존하고, 최신 full checkpoint를 별도 실행 폴더로 이관합니다.
bash scripts/run_pretraining_yarn_ngc.sh migrate \
  --source-run training/runs/exp21_100b_32k

# 새 YaRN 경로의 CUDA 수치 검사를 실행합니다.
bash scripts/run_pretraining_yarn_ngc.sh check-model

# PASS를 확인한 뒤 저장된 위치부터 이어갑니다.
bash scripts/run_pretraining_yarn_ngc.sh train --resume --wandb
```

출력은 **`training/runs/exp21_100b_32k_yarn`**입니다. 기존 packed 데이터와
**`training/artifacts/exp21_100b_32k`**의 준비된 데이터 순서를 재사용합니다.
데이터를 다시 준비하거나 packing할 필요가 없습니다. 남은 4K를 마친 뒤
8K→16K→32K가 자동으로 진행됩니다. 4K까지만 멈추도록 `--max-steps`를 지정한 경우는
그 제한이 우선합니다. 수치 검사와 profile 명령은 학습을 진행하거나 cursor를 소비하지 않습니다.

이관은 **4K에서 저장한 full checkpoint**만 허용합니다. 4K 마지막 update까지는 가능하지만,
이미 Linear PI로 8K update를 진행했다면 자동 이관하지 않습니다. 실행 중인 원본,
같거나 중첩된 실행 경로, 이미 존재하는 출력, 다른 데이터·모델·LR·seed·Torch 버전·
원본 학습 코드도 거부합니다. 저장 간격과 보관 개수만 다른 것은 허용합니다.
새 경로에서의 이후 `--resume`도 설정·코드·데이터 identity를 엄격하게 검사합니다.

원본 checkpoint 크기와 비슷한 추가 디스크 공간이 필요합니다. 모델과 Adam을 CPU에서
읽고 저장하므로 CPU RAM도 충분해야 하며, 수십 GB checkpoint는 몇 분 걸릴 수 있습니다.
`--dry-run` 결과의 `source_checkpoint_bytes`로 실제 파일 크기를 확인합니다. 이관은 별도
임시 디렉터리에서 모두 저장한 뒤 게시하므로, 저장 실패 시 미완성 run이 생기지 않습니다.
원본 checkpoint·metrics·state를 수정하지 않으며 이관 근거는 새 run의 `migration.json`에 남깁니다.

## 성능·수치 검증과 기록

YaRN의 GPU 성능은 기존 Linear PI 측정과 별개입니다. 확장 단계 속도와 VRAM을 확인하려면
새 출력 경로로 다음을 실행합니다. 같은 출력 폴더를 다시 사용하려면 `--profile-output`으로
빈 경로를 지정합니다.

```bash
bash scripts/run_pretraining_yarn_ngc.sh profile-mixed --stage extend8k
bash scripts/run_pretraining_yarn_ngc.sh profile-mixed --stage extend16k
bash scripts/run_pretraining_yarn_ngc.sh profile-mixed --stage extend32k
```

기본 결과는 `training/profiles/exp21_yarn_<stage>/summary.json`에 저장하며 CUDA 오류도
기록합니다. YaRN 수치 검사는 `training/artifacts/exp21_100b_32k/yarn/check-model.json`에
저장합니다. 기존 `check-model.json`·Linear PI profile·review를 덮어쓰지 않습니다.
기존 EXP21 launcher의 `review`는 원래 Linear PI 실행에 대한 검사이며 YaRN 검증으로
사용하지 않습니다.

W&B는 기존 `.env`의 project·인증·mode와 같은 metric 이름을 사용합니다. 새 실행의 기본
이름은 **`pretraining_v2_exp21_yarn`**이며 `--wandb-name`으로 변경합니다. 원본에서 저장된
step까지의 유효한 JSONL 기록을 복사하므로 새 W&B run에도 이전 4K 그래프를 채울 수 있습니다.
원래 run은 별도로 보존합니다. `.env`에 `WANDB_RUN_ID`를 명시했다면 새 run용 ID를 사용하거나
자동 발급을 사용해야 합니다. 기존 observer 상태를 새 실행 폴더로 복사하지 않습니다.

Stage export는 **`dmt-yarn-stage-export`** 형식으로 YaRN 파라미터까지 기록합니다.
YaRN export는 기존 PI loader 대신 다음 경로로 읽습니다.

```bash
bash scripts/run_pretraining_yarn_ngc.sh generate \
  training/runs/exp21_100b_32k_yarn/exports/extend32k \
  --prompt "안녕하세요" --max-new-tokens 32
```

CPU 통합 검사는 이관 직후의 전체 상태 보존, 남은 4K의 동일 결과, 자동 단계 전환,
여러 단계의 중단·재개, 주파수·회전·sink forward/backward, export 후 logits와 원본
보존을 확인합니다. CPU 통과는 NGC/B200의 CUDA·BF16 검사나 장문맥 품질 평가를
대신하지 않습니다. 긴 입력의 validation loss 및 별도 장문맥 품질 평가는 학습 후에도 필요합니다.

## 참고 문헌

- Bowen Peng, Jeffrey Quesnelle, Honglu Fan, Enrico Shippole.
  [YaRN: Efficient Context Window Extension of Large Language Models](https://arxiv.org/abs/2309.00071v3).
  주파수 대역별 보간과 attention temperature의 근거입니다.
- [저자 공식 구현](https://github.com/jquesnelle/yarn)과
  [Transformers RoPE 구현](https://github.com/huggingface/transformers/blob/main/src/transformers/modeling_rope_utils.py)을
  관련 구현으로 연결합니다. 본 프로젝트는 해당 패키지를 새로 의존하지 않고 별도 모듈로 구현합니다.
