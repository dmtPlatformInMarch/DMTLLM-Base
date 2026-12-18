# DMTLLM 사전학습 실행 가이드

[프로젝트 소개](../README.md) · [학습 데이터 형식](../data/PACKED_DATASET_FORMAT.md) · [단계 전환과 복구](YARN_CONTINUATION.md) · [모델 변환](../hf_export/README.md)

자체 데이터가 있다면 [패킹 및 설정 생성 가이드](CUSTOM_DATA.md)부터 시작하세요. 처음이라면 **1절**에서 체크포인트를 저장하고 학습을 재개해 보세요. **2절 이후**는 공개 모델의 학습 실험인 EXP21을 기준으로 설명합니다. 두 경로 모두 Linux에서 저장소 루트를 작업 디렉터리로 사용합니다.

## 1. 학습과 체크포인트 재개 실습

[README의 환경 설정 방법](../README.md#학습과-체크포인트-재개-실습)에 따라 CUDA용 PyTorch와 학습 의존성을 설치한 뒤 실행하세요.

```bash
bash scripts/run_tiny_pretraining.sh
```

[스크립트](../scripts/run_tiny_pretraining.sh)는 매번 새로운 임시 폴더에서 다음 작업을 수행합니다. 실제 실행에 쓰는 CLI와 [테스트용 데이터 생성 코드](../tests/test_final_pretraining.py)를 함께 사용하므로 `tests/`도 필요합니다.

1. 합성 코퍼스와 소형 모델 설정을 만들고 `prepare`로 학습할 구간과 순서를 정합니다.
2. `train --max-steps 1`로 첫 업데이트를 끝내고 검증 결과와 체크포인트를 저장합니다.
3. `train --resume`으로 이어서 총 8번 업데이트합니다. 4·8·16·32토큰 단계마다 두 번씩 학습합니다.
4. 최종 상태가 `complete`, 스텝이 8, 예측 토큰 수가 2,048인지 확인하고 결과 폴더를 출력합니다.

마지막 줄의 `Results` 뒤에 나온 폴더에서 `state.json`, `metrics.jsonl`, `checkpoints/`, `exports/`를 살펴보세요. 임시 폴더는 자동 삭제하지 않습니다. 실습의 기존 테스트 설정은 실험 번호 20과 `base4k` 등의 단계명을 사용합니다. 실제 길이는 축소되어 있으며 이 결과로 3.21B 모델의 처리량이나 성능을 추정할 수 없습니다.

연속 학습과 재개 후의 가중치·옵티마이저·난수 상태까지 비교하려면 아래 테스트를 실행하세요.

```bash
PYTHONPATH=tests python -m unittest -v test_exp21_pretraining.Exp21RuntimeTests test_yarn_continuation.YarnTests
```

## 2. 전체 학습 계획과 코드 읽기

```bash
python -m training.yarn_main describe
```

코퍼스 없이 설정을 읽어 단계별 길이, 배치 구성, 학습률과 토큰 예산을 JSON으로 출력합니다. EXP21은 모델을 새로 초기화한 뒤 4K에서 시작합니다. 같은 실행 안에서 8K, 16K, 32K로 자동 전환하며 옵티마이저 상태와 누적 스텝을 유지합니다.

| 단계 | 누적 스텝 범위 | 주 문맥 배치 크기 | 혼합할 4K 배치 크기 | 업데이트당 누적 횟수 | 기준 학습률 |
|---|---:|---:|---:|---:|---|
| base4k | 1–73,432 | 4 | — | 64 | 1,024스텝 워밍업 후 1e-3 → 1e-4 |
| extend8k | 73,433–77,247 | 2 | 4 | 64 | 1e-4 |
| extend16k | 77,248–82,969 | 1 | 4 | 64 | 1e-4 |
| extend32k | 82,970–95,367 | 1 | 8 | 32 | 1e-4 → 1e-5 |

예를 들어 8K에서는 2개 구간을 담은 8K 배치 세 번과 4개 구간을 담은 4K 배치 한 번을 묶어 16회 반복합니다. 한 업데이트의 예측 토큰 수는 `(3 × 2 × 8192 + 4 × 4096) × 16 = 1,048,576`입니다. 모든 확장 단계에서 긴 문맥의 비중은 토큰 기준 75%입니다.

| 코드 | 역할 |
|---|---|
| [final_data.py](final_data.py) · [ordered_data.py](ordered_data.py) | 패킹 데이터 검증, 고정된 학습 순서와 평가 구간 구성 |
| [yarn_config.py](yarn_config.py) · [final_config.py](final_config.py) | 단계별 YaRN 배율, 마이크로배치 순서와 학습률 계산 |
| [yarn_training.py](yarn_training.py)의 `train_update` | 각 배치 손실에 토큰 비율을 곱해 역전파하고 누적 후 그래디언트 클리핑과 옵티마이저 업데이트 수행 |
| [decoder.py](../model/decoder.py) · [sink_lse.py](../model/sink_lse.py) | 디코더 순전파, 로컬·글로벌 어텐션과 학습 가능한 sink 계산 |
| [yarn_checkpoint_io.py](yarn_checkpoint_io.py) · [yarn_export.py](yarn_export.py) | 다음 단계 진입점 보존과 완료 모델 내보내기 |

## 3. GPU 환경과 입력 준비

원본 학습은 NVIDIA B200 180GB 한 장에서 FP32 파라미터와 Adam 상태, BF16 자동 혼합 정밀도, Flex-LSE를 사용했습니다. 아래는 일반 Linux에서 CUDA 12.8용 PyTorch를 사용하는 예입니다. NGC에서는 컨테이너의 PyTorch를 유지하고 [환경별 설치 안내](../scripts/README.md)를 따르세요.

```bash
python3.12 -m venv .venv-gpu
source .venv-gpu/bin/activate
python -m pip install torch==2.10.0 torchvision==0.25.0 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r requirements.txt
python -c 'import torch; print(torch.__version__, torch.cuda.get_device_name(0), torch.cuda.is_bf16_supported())'
```

**전체 실행에는 별도로 준비한 패킹 데이터가 필요합니다.** Git에는 원본 코퍼스가 없으며 `prepare`는 이미 패킹된 토큰에서 읽을 순서를 만듭니다. 원문 수집이나 토큰화는 이 명령의 범위에 포함되지 않습니다.

- [토크나이저](../tokenizer/README.md)의 SHA-256과 특수 토큰 ID를 확인하세요. 데이터의 `manifest.json`에서 `tokenizer.path`가 실제 파일을 가리켜야 합니다.
- [Packed Dataset v1](../data/PACKED_DATASET_FORMAT.md) 형식으로 `data/corpora/packed/v1/`에 `manifest.json`과 `train/`, `validation/`의 그룹별 `.bin`·`.idx`를 준비합니다.
- [기본 설계](pretraining_exp21_100b_32k_plan.json)는 원본 manifest와 토크나이저의 해시, 46개 그룹별 할당량을 전제로 합니다. 같은 형식의 새 코퍼스도 manifest 해시가 다르면 거부됩니다.

### 자체 코퍼스를 쓰려면

[내 데이터로 사전학습하기](CUSTOM_DATA.md)에서 TXT·JSONL을 패킹하고 코퍼스별 설정을 자동 생성할 수 있습니다. 짧은 문서는 고정 4K 학습, 장문 문서가 충분하면 네 단계 YaRN 학습을 선택하세요. 아래 4절의 EXP21 원본 설정 대신 생성된 설정으로 실행합니다.

## 4. 준비, 첫 업데이트, 연속 학습

아래 변수는 같은 셸에서 유지하세요. `final_main`은 기본 실험이 EXP20이므로 준비할 때 EXP21 설정을 명시합니다. 새 실행에는 이전 실험의 `migrate`가 필요 없습니다.

```bash
PREP=configs/exp21_pretraining_100b.json
TRAIN=configs/exp21_pretraining_100b_yarn.json
python -m training.yarn_main --config "$TRAIN" describe
python -m training.final_main --config "$PREP" prepare
python -m training.yarn_main --config "$TRAIN" check-model --device cuda
```

기본 준비 폴더 `training/artifacts/exp21_100b_32k/`에 `data-plan.json`, `orders.json`과 순서 파일이 생성됩니다. 준비 중 중단됐다면 같은 설정으로 `prepare --resume`을 사용합니다. 모델 검사 결과는 `yarn/check-model.json`에서 확인합니다.

```bash
python -m training.yarn_main --config "$TRAIN" train --device cuda --max-steps 1
```

첫 실행에는 커널 컴파일과 검증 시간이 포함됩니다. `main checkpoint committed at update 1`과 `state.json`의 `stopped`를 확인한 뒤 같은 설정으로 계속합니다.

```bash
python -m training.yarn_main --config "$TRAIN" train --device cuda --resume
```

`--max-steps`는 **누적 스텝 상한**입니다. 1스텝에서 재개해 한 번 더 업데이트하려면 `--resume --max-steps 2`를 사용합니다. 상한 없이 재개하면 계획 끝까지 진행합니다.

32K는 기본으로 블록 단위 activation checkpointing을 사용합니다. 16K에서도 활성값 메모리를 줄이려면 학습 명령에 `--activation-checkpoint-stage extend16k`를 추가하세요. 실행할 때마다 지정하는 옵션이며 디스크 체크포인트 저장 주기와는 독립적입니다.

## 5. 진행 확인과 복구

기본 출력 경로를 쓰는 경우 다른 터미널에서 아래와 같이 확인합니다.

```bash
RUN=training/runs/exp21_100b_32k_yarn
tail -f "$RUN/metrics.jsonl"
```

`train` 이벤트의 `stage`, `step`, `loss`, `train_tokens_per_second`를 확인합니다. 기본적으로 256스텝마다 고정 4K 검증과 체크포인트 저장을 수행하고 확장 단계에는 장문 검증을 추가합니다. 그룹별 검증은 1,024스텝마다 수행합니다. [웹 모니터](../monitoring/README.md)는 같은 서버에서 실행합니다.

| 출력 경로 | 용도 |
|---|---|
| `state.json` · `metrics.jsonl` | 현재 상태 요약과 학습·검증 이력 |
| `checkpoints/latest.json` · `checkpoints/step-*.pt` | 재개할 최신 저장점과 모델·옵티마이저·스케줄러·난수·데이터 위치. 정기 저장본은 최근 5개 유지 |
| `checkpoints/stages/extend32k/checkpoint.pt` | 16K 완료 후 32K 첫 업데이트 직전 상태. 8K와 16K 진입점도 별도 보존 |
| `exports/extend32k/` | 32K 학습 완료 후 추론·평가·변환에 쓰는 모델. 옵티마이저 상태는 빠져 있음 |

오류로 중단됐다면 마지막 로그보다 `checkpoints/latest.json`의 저장 시점을 기준으로 복구하세요. 신뢰하는 체크포인트만 사용하고 코드 버전, PyTorch 빌드, 설정, 패킹 데이터와 준비 폴더를 함께 보관하세요. 재개 시 호환성 검사가 실패하면 원래 실행 환경과 데이터 해시부터 비교합니다. 특정 단계로 되돌릴 때는 [진입점 복구 절차](YARN_CONTINUATION.md)를 따르세요.

## 6. 완료된 모델로 생성하기

```bash
python -m training.yarn_main generate training/runs/exp21_100b_32k_yarn/exports/extend32k \
  --device cuda --prompt "인공지능은 데이터를 바탕으로" --max-new-tokens 64 \
  --sample --temperature 0.8 --top-p 0.95 --top-k 64
```

이후 [Transformers 변환 및 출력 대조](../hf_export/README.md), [웹 데모](../demo/README.md), [벤치마크 평가](../evaluation/README.md)를 진행할 수 있습니다.

추가 자료 · [초기 Linear PI 설계](EXP21_PRETRAINING.md) · [NGC 실행기](../scripts/README.md) · [Aim](AIM_TRACKING.md) · [W&B](WANDB_TRACKING.md)
