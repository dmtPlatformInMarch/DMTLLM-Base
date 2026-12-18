# W&B로 본학습 기록하기

학습기의 `metrics.jsonl`을 별도 프로세스가 읽어 W&B에 기록합니다. 이전 실행의 상태 파일을 새 실행 폴더에 복사하지 마세요.

```bash
python -m pip install -r requirements-wandb.txt
python -m training.yarn_main --config training/runs/custom/long/train.json train --device cuda --wandb
```

위 명령은 [자체 데이터 YaRN 설정 및 순서 준비](CUSTOM_DATA.md)를 마친 경우에 사용합니다. 재개 시 같은 설정에 `--resume`을 추가하세요.

## 환경과 재개

환경변수 또는 저장소 루트의 로컬 `.env`에 `WANDB_PROJECT`를 지정하세요. 온라인 기록에는 W&B 인증이 필요합니다.

루트 `.env`의 `WANDB_*` 설정을 사용합니다. API 키·프로젝트 이름은 기존 파일을 그대로
사용하며 파일을 수정하지 않습니다. `.env`에 있는 키는 같은 이름의 process 환경변수보다
우선합니다. 파일에 없는 `WANDB_*`는 process 환경변수를 유지합니다. Shell `source`로
실행하지 않으며 다른 종류의 환경변수는 읽지 않습니다.

현재 설정인 `WANDB_LOG_MODEL=false`, `WANDB_WATCH=false`에 따라 모델·checkpoint
artifact와 gradient/parameter histogram은 올리지 않습니다. 코드·Git·자동 시스템 정보
수집도 끄고 기존 JSONL scalar를 기록합니다. API 키와 `.env` 내용은 run config나 복구
receipt에 넣지 않습니다. HF Trainer에서 사용하던 두 변수는 HF callback 전용이므로
기록기가 별도로 이 정책을 적용합니다. 나중에 둘 중 하나를 활성화하면 지원하지 않는
정책이라는 오류를 남기며 학습은 계속합니다.

학습 재개 시 같은 출력 폴더와 설정을 유지하세요.

```bash
python -m training.yarn_main --config training/runs/custom/long/train.json train --device cuda --resume --wandb
```

## 과거 로그와 checkpoint 복원

처음 연결하면 남아 있는 `metrics.jsonl`의 완성된 줄을 처음부터 읽습니다. Aim DB를
변환할 필요는 없습니다. 기록되지 않았거나 삭제된 과거 metric은 복구할 수 없으며,
과거 지표의 x축은 실제 optimizer update를 사용하지만 W&B 업로드 시각은 현재입니다.

자동 실행에서는 trainer가 checkpoint를 복원하고 그 이후의 미확정 JSONL tail을 정리한
다음 새 `state.json`을 쓸 때까지 기다립니다. 따라서 checkpoint 이후 폐기된 학습 구간을
처음부터 유효한 기록으로 올리지 않습니다. 마지막 checkpoint보다 최근에 계산했으나
저장되지 않은 update는 기존 trainer 정책에 따라 다시 계산합니다.

정상 종료 후 재개하고 기존 로그 prefix가 같으면 로컬 receipt에 저장한 W&B run ID를
`resume=allow`로 재사용하며 이미 보낸 줄은 건너뜁니다. Run **이름**은 ID와 별개입니다.
로그가 이미 업로드한 구간보다 뒤로 돌아갔거나 내용이 변경되면 W&B의 append-only
history에 덮어쓰지 않고 **같은 이름·새 ID**로 유효한 전체 기록을 다시 전송합니다.
SDK 강제 종료·전송 오류로 전달 여부가 불확실한 경우에도 같은 방식으로 재생합니다.
이 경우 예전 run이 프로젝트에 남을 수 있으며 현재 URL은 최신 receipt와 observer log에서
확인합니다. `WANDB_RUN_ID`는 첫 연결에서만 명시적으로 사용할 수 있으며 일반적으로
지정하지 않고 receipt에 맡깁니다. `WANDB_RESUME_FROM`/`WANDB_FORK_FROM`은 사용하지 않습니다.

SDK queue의 완료를 확인하기 위해 정상 중단 시 `finish()`까지 기다립니다. 30초 안에
기록기가 종료하지 않으면 경고 후 종료하며, 다음 연결은 유효한 JSONL에서 다시 복구합니다.
`training/wandb/`는 로컬 파일이므로 재개 사이에 보존합니다.

## 기록 지표

Aim에서 기록하던 모든 유한 scalar를 유지합니다. Loss·token 수·base LR·μP parameter-group
LR/weight decay·gradient norm·sink 값/gradient·처리량·경과 시간·VRAM·checkpointing 상태와
전체/그룹별/장문맥 validation을 포함합니다. 원본 JSONL과 평가 주기는 바꾸지 않습니다.
메모리는 기존처럼 bytes에서 decimal GB로 바꾸고 평가 `tokens`는 `evaluation_tokens`로
표시합니다. `null`·NaN/Inf는 기록하지 않습니다.

Aim의 context는 W&B metric 경로로 옮깁니다.

| 예시 | W&B metric |
| --- | --- |
| 4K train loss | `train/base4k/loss` |
| Train throughput | `train/base4k/train_tokens_per_second` |
| μP group 2 LR | `train/base4k/parameter_group_2/parameter_group_lr` |
| 4K validation loss | `validation/base4k/context_4096/loss` |
| 32K 한국어 validation | `validation/extend32k/context_32768/groups/ko/loss` |

모든 그래프의 공통 x축은 HF callback과 같은 **`train/global_step`**입니다. W&B 내부
`_step`은 이벤트마다 증가하므로 optimizer update 수와 다를 수 있습니다. 같은 update의
train·validation·그룹별 평가를 별도 history row로 남겨 어느 것도 누락하지 않습니다.
Optimizer 정책·checkpoint 정책·학습 상태는 summary에도 기록합니다.

## 독립 실행과 오류 확인

학습을 재시작하지 않고 이미 실행 중인 학습에 연결하거나, 중단된 run의 과거 로그만
가져올 수도 있습니다. 자동 `--wandb`와 수동 기록기를 동시에 실행하지 않습니다.

```bash
bash scripts/run_wandb_tracking.sh \
  --run-dir training/runs/custom/long/run --follow
# 현재 파일만 전송하려면 --follow를 생략합니다.
```

독립 실행은 checkpoint 복원을 기다리지 않고 현재 파일을 바로 읽습니다. checkpoint에서
학습을 재개할 예정이면 수동 실행보다 `train --resume --wandb`를 사용합니다.

```bash
tail -n 40 training/wandb/bridges/*.log
pgrep -af 'training[.]wandb_tracking'
```

자동 실행은 PID·Python 경로·log 경로를 터미널에 출력합니다. Bridge log에는 준비,
checkpoint 대기, run URL, 전송한 줄 수와 마지막 update를 출력합니다. 인증·SDK·네트워크
오류가 나면 학습 터미널에 경고를 내며 학습과 checkpoint 저장은 계속합니다. 원인을
해결한 뒤 독립 실행으로 기존 JSONL을 다시 가져올 수 있습니다.

기본 Python은 `.venv/bin/python`입니다. `--wandb-python` 또는 `DMT_WANDB_PYTHON`으로
바꿉니다. 자동 실행의 `--wandb-env-file`, `--wandb-local-root`, `--wandb-name`에 대응하는
독립 실행 옵션은 `--env-file`, `--local-root`, `--name`입니다. 기본 로컬 저장 경로는
`training/wandb/`이며 receipt는 `bridges/*.json`, SDK 파일은 그 아래 `wandb/`에 둡니다.
`WANDB_DIR`가 있으면 SDK 파일만 그 경로에 저장합니다. `.env`, SDK 파일과 receipt는
Git에서 제외합니다. 학습 기록은 실행 폴더에 보관하세요.

`WANDB_MODE=offline`에서는 서버에 전송하지 않고 SDK 파일을 보존합니다. Offline SDK는
이전 세션의 일반 resume을 지원하지 않아 새 연결마다 새 ID에 전체 JSONL을 재생합니다.
인터넷 연결 후 해당 offline run을 CLI로 업로드할 수 있습니다.

```bash
.venv/bin/wandb sync training/wandb/wandb/offline-run-<timestamp>-<id>
```

## 검증과 참고

CPU packed fixture에서 중단 후 `--resume --wandb`를 실행해 과거 loss와 새 loss가 이어지고,
model·Adam·RNG·cursor가 추적 없는 연속 학습과 bitwise 일치하는지 검증합니다. 실제
W&B SDK는 별도 환경의 offline 모드에서 train·validation scalar와 파일 보존을 검증합니다.
사용자 계정의 online 인증·프로젝트 접근은 학습 서버에서 확인합니다.

- [Hugging Face WandbCallback 구현](https://github.com/huggingface/transformers/blob/v4.57.1/src/transformers/integrations/integration_utils.py): 환경변수 정책과 custom step axis의 기준입니다.
- [W&B run API 구현](https://github.com/wandb/wandb/blob/main/wandb/sdk/wandb_run.py): `log`, `define_metric`, `finish` 동작의 기준입니다.
- [W&B settings 구현](https://github.com/wandb/wandb/blob/main/wandb/sdk/wandb_settings.py): ID 기반 resume, offline과 수집 비활성화 설정을 참고합니다.
