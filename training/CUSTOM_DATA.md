# 내 데이터로 DMTLLM 사전학습하기

기존 가중치 없이 모델을 새로 초기화합니다. 원본 EXP21 코퍼스나 체크포인트는 필요 없습니다. Linux, Python 3.12 및 [학습 의존성](../requirements.txt)을 준비하고 저장소 루트에서 실행하세요.

| 목적 | 설정 생성 옵션 | 실행기 | 샘플링 |
|---|---|---|---|
| 짧은 글, 기사, 문장 위주 학습 | `--steps N` | `python -m training` | 4K 구간 복원추출. 같은 구간을 여러 번 볼 수 있음 |
| 긴 문서를 포함한 4K → 32K 학습 | `--stage-steps A B C D` | `python -m training.yarn_main` | 고정 순서. 확장 단계는 단일 문서 구간 75%와 4K 구간 25% |
| 소형 모델로 먼저 검증 | 위 옵션에 `--tiny` 추가 | 위와 동일 | 4층, 폭 192, FP32. 길이는 4·8·16·32 **토큰** |

고정 문맥 실행기는 [공식 토크나이저](../tokenizer/README.md)의 SHA-256을 검사합니다. YaRN은 사용자 Tokenizers JSON도 지원하며 어휘 크기가 바뀌면 모델 설정과 μP base shapes를 새로 생성합니다. 다른 토크나이저를 쓰면 기존 가중치와 토큰 ID가 호환된다고 가정할 수 없습니다.

## 1. 입력 파일 준비

- UTF-8 `.txt`는 줄마다 문서 하나입니다. 문단과 개행이 중요한 장문은 `.jsonl`의 한 레코드에 문서 전체를 넣으세요. 둘 다 `.gz`를 지원합니다.
- JSONL 기본 키는 `text`입니다. 다른 키는 `--field content`처럼 지정합니다. 빈 줄과 공백 문서는 건너뛰고 형식 오류는 파일명과 행 번호로 알립니다.
- 학습·검증 파일을 미리 분리하세요. 같은 파일을 두 번 읽으면 중단합니다. 서로 다른 파일 간 내용 중복 제거는 사용자가 준비하는 단계에 속합니다.
- 파일 대신 폴더를 넘기면 하위 폴더까지 탐색합니다. 예를 들어 `train/ko/a.jsonl`, `train/en/b.txt`와 `validation/ko/c.jsonl`, `validation/en/d.txt`를 두세요. 첫 하위 폴더 이름이 그룹입니다. 바로 아래 파일은 `default`로 묶고 두 split의 그룹 이름은 일치해야 합니다.

```json
{"text":"첫 번째 문서입니다.\n같은 문서의 다음 문단입니다."}
{"text":"두 번째 문서입니다."}
```

## 2. 한 번 패킹하고 여러 실험에서 재사용

```bash
DATA=data/corpora/my-data
TOK=tokenizer/artifacts/bpe_128k_weighted_15lang_code/tokenizer.json
python -m training.custom pack --train data/corpora/raw/train.jsonl \
  --validation data/corpora/raw/validation.jsonl --tokenizer "$TOK" --output "$DATA"
```

`--tokenizer`에는 로컬 `tokenizer.json`을 지정합니다. 기본 종료 토큰은 `<|end_of_text|>`이며 사용자 토크나이저는 예를 들어 `--eot-token '</s>'`로 바꿀 수 있습니다. 자동 패딩·잘림·특수 토큰 추가 없이 인코딩하고 문서 끝에 EOT를 한 번 붙입니다. 원문에 EOT ID가 들어오면 중단합니다.

[Packed v1](../data/PACKED_DATASET_FORMAT.md)의 `manifest.json`, 토크나이저 사본, split·그룹별 `.bin`과 `.idx`를 만듭니다. `--shard-tokens` 기본값은 1억이며, 이보다 긴 문서 한 건도 분할하지 않습니다. 메모리는 토큰화 배치와 가장 긴 단일 문서 크기에 영향을 받습니다. **패킹과 설정 생성 모두 기존 출력 폴더를 덮어쓰지 않습니다.**

클라우드 전송 시에는 패킹한 폴더 전체를 같은 저장소 상대 경로로 복사하세요. manifest의 토크나이저 경로는 패킹할 때 지정한 출력 경로를 따릅니다. 절대 경로를 사용했다면 대상에서도 그 경로가 필요합니다. 대상에서 아래 설정을 생성할 때 `--verify-bins`를 붙이면 모든 토큰 파일의 SHA-256까지 검사합니다. 기본 검사는 인덱스, 파일 크기와 토크나이저를 확인합니다.

## 3A. 고정 문맥 학습

```bash
JOB=training/runs/custom/news
python -m training.custom configure --dataset "$DATA" --output "$JOB" \
  --steps 100 --warmup 5 --micro-batch-size 1 --accumulation 8 --verify-bins
python -m training --config "$JOB/train.json" describe
python -m training --config "$JOB/train.json" train --device cuda --max-steps 1
python -m training --config "$JOB/train.json" train --device cuda --resume
```

예제는 업데이트마다 4,096 × 1 × 8 = 32,768개, 총 3,276,800개 토큰을 예측합니다. 설정을 생략하면 배치 4, 누적 64입니다. 학습·검증 양쪽에 각각 최소 한 샤드가 4,097토큰 이상이어야 합니다. 한 구간이 EOT를 지나 다음 문서로 이어질 수 있습니다. 이 경로는 학습 체크포인트를 저장하며 YaRN의 단계별 export는 생성하지 않습니다.

## 3B. 네 단계 YaRN 학습

```bash
JOB=training/runs/custom/long
python -m training.custom configure --dataset "$DATA" --output "$JOB" \
  --stage-steps 77 4 6 13 --warmup 5 --verify-bins
python -m training.yarn_main --config "$JOB/train.json" describe
python -m training.final_main --config "$JOB/prepare.json" prepare
python -m training.yarn_main --config "$JOB/train.json" train --device cuda --max-steps 1
python -m training.yarn_main --config "$JOB/train.json" train --device cuda --resume
```

네 값은 각각 **업데이트 횟수**입니다. 위 예제는 총 100스텝, 104,857,600개 예측 토큰입니다. 기본 모델은 EXP21의 배치 구성과 학습률을 사용합니다. 두 경로 모두 워밍업 기본값은 첫 단계 업데이트 수의 10%를 내림한 값과 1,024 중 작은 값입니다. `--seed` 기본값은 42입니다.

- 생성기는 샤드별 연속 구간 수에 비례해 그룹별 4K 할당량을 나눕니다. 기본 단계와 확장용 짧은 구간은 겹치지 않습니다. 길이가 다른 장문 구간 간에는 같은 원문이 쓰일 수 있습니다.
- 문서별 장문 구간 수는 EOT 포함 길이를 L, 문맥 길이를 C라고 할 때 `floor((L - 1) / C)`입니다. 검증에도 32K 구간이 최소 하나 필요합니다. 부족하면 해당 길이의 스텝을 줄이거나 문서를 추가하세요. 짧은 문장만 있다면 3A를 사용하세요.
- 생성된 `plan.json`, `reference.json`, `order-reference.json`은 해당 실험 전용입니다. `prepare`는 `orders/`에 학습 순서를 고정합니다. 이미 준비를 마쳤다면 학습 재개 시 이 단계를 반복하지 않습니다.

## 4. 결과 확인

두 경로 모두 `$JOB/run/state.json`, `metrics.jsonl`, `checkpoints/`가 생성됩니다. `--max-steps`는 누적 상한입니다. YaRN 단계별 추론 모델은 `$JOB/run/exports/`에 생성됩니다. 재개할 때는 설정·모델·준비 파일·패킹 데이터·실행 환경을 보존하세요. 기존 EXP21의 체크포인트를 새 데이터로 이어 학습하는 기능은 포함하지 않습니다.

외부 파일 없이 임시 토크나이저, 합성 한영 그룹, 패킹, 설정 생성, 학습과 재개, 오류 처리를 검증하려면 다음을 실행합니다.

```bash
PYTHONPATH=tests python -m unittest -v test_custom_corpus
```
