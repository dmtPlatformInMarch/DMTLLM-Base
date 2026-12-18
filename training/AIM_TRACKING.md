# Aim으로 학습 기록 보기

`training.final_main`의 선택적 Aim 기록기는 `metrics.jsonl`을 읽어 별도 프로세스에서 지표를 저장합니다. YaRN 학습에는 [W&B](WANDB_TRACKING.md) 또는 [로컬 모니터](../monitoring/README.md)를 사용할 수 있습니다.

## 환경 확인과 실행

Aim을 설치한 환경에서 다음 명령으로 import를 확인하세요.

```bash
.venv/bin/python -c 'from aim import Run; print("Aim import OK")'
```

새 초기화로 20번 본학습을 시작하며 Aim도 함께 실행합니다.

```bash
bash scripts/run_pretraining_100b_ngc.sh train --aim
```

같은 학습의 checkpoint를 재개할 때도 옵션을 붙입니다.

```bash
bash scripts/run_pretraining_100b_ngc.sh train --resume --aim
```

Aim을 사용하지 않을 때는 `--aim`을 생략합니다. Aim 설정은 모델·optimizer·sampler
설정이나 checkpoint identity에 들어가지 않으므로 기존 20번 checkpoint에서도 켜거나
끌 수 있습니다. 검증한 학습 runtime·설계 JSON·order·reference는 변경하지 않습니다.
기존 GPU profile과 review를 Aim 연동 때문에 다시 실행할 필요는 없습니다.

별도 터미널에서 UI를 실행합니다. `--yes`는 저장소가 아직 없을 때 초기화를 허용합니다.

```bash
.venv/bin/aim up \
  --repo training/aim \
  --host 127.0.0.1 \
  --port 43800 \
  --yes
```

본인 PC에서 아래 SSH tunnel을 연결하고 브라우저로
`http://localhost:43800`을 엽니다. `USER@TRAIN_SERVER`는 실제 접속 정보로 바꿉니다.
컨테이너와 SSH 접속 대상의 네트워크가 분리되어 있으면 해당 포트 연결도 필요합니다.

```bash
ssh -N -L 43800:127.0.0.1:43800 USER@TRAIN_SERVER
```

## 이미 실행 중인 학습과 과거 기록

학습을 중단하지 않고 별도 터미널에서 연결합니다. 이미 기록한 로그를 먼저 읽고
2초 간격으로 새로운 완전한 줄을 확인합니다. 아직 로그가 없으면 기다립니다.

```bash
bash scripts/run_aim_tracking.sh \
  --run-dir training/runs/exp20_100b_32k \
  --repo training/aim \
  --follow
```

현재 파일만 가져온 뒤 종료하려면 `--follow`를 생략합니다. 이 경우 로그 파일이
존재해야 합니다. 위 명령을 다시 실행하면 완료한 부분을 건너뛰고 이어서 기록합니다.
`--follow`는 학습이 정상 중단돼도 계속 기다리며 Ctrl+C로 종료합니다.
같은 source와 Aim 저장소에 두 연동 프로세스가 기록하는 것은 lock으로 차단합니다.
독립 연동을 실행하고 있다면 trainer에서는 `--aim`을 생략합니다.

환경과 저장소 이름은 다음 옵션으로 바꿉니다. `--aim-python`은 환경 디렉터리가 아니라
Python 실행 파일의 경로입니다.

```bash
bash scripts/run_pretraining_100b_ngc.sh train --aim \
  --aim-python .venv/bin/python \
  --aim-repo training/aim \
  --aim-experiment exp20_100b_32k
```

자동 기록기는 **`--aim-python` → `DMT_AIM_PYTHON` → 프로젝트의 `.venv/bin/python`**
순서로 선택합니다. Standalone 실행기는 `DMT_AIM_PYTHON` 또는 프로젝트의
`.venv/bin/python`을 사용합니다. 기존 환경변수에 다른 Python이 지정돼 있으면 해당
값을 수정하거나 `unset DMT_AIM_PYTHON`으로 기본값을 사용합니다.
Aim 저장소는 corpus·prepared orders·학습 출력 폴더와 분리합니다.

## 기록하는 지표

Optimizer update 번호를 Aim의 `step`으로 사용합니다. `subset`, `stage`, 평가 문맥 길이,
group, parameter group을 context로 구분하므로 서로 다른 평가 결과가 덮어써지지 않습니다.

| 기록 | 내용 |
|---|---|
| Train | loss, 누적 tokens, base LR, clipping 전 gradient norm, sink gradient·logit |
| Optimizer | 실제 μP parameter group별 LR·weight decay, optimizer 정책 metadata |
| 성능 | train tokens/s, elapsed seconds, peak allocated·reserved GB |
| 실행 설정 | activation checkpointing, stage별 update 번호 |
| Validation | 4K·현재 긴 문맥의 loss, 평가 tokens·unique windows |
| Group validation | 언어·코드·보충 group별 loss와 평가량 |
| Run metadata | 원본 run identity·run spec·학습 상태·마지막 오류·실제 checkpoint 저장 정책 |

메모리는 decimal GB로 변환합니다. 평가 표본이 없어 loss가 `null`인 group은 loss를
기록하지 않으며, 존재하는 평가 수량은 남깁니다. 비수치·비유한 값은 scalar에서 제외합니다.
Aim이 직접 수집하는 시스템 정보와 터미널 복사는 끕니다. 따라서 표시하는 VRAM과 속도는
observer 자체가 아니라 trainer가 생성한 수치입니다. 원본에 없는 GPU utilization은
새로 측정하지 않습니다.

## 중단·재개와 로그 되돌림

원본 JSONL과 trainer의 checkpoint가 기준입니다. 연동 상태에는 Aim run hash·소비한
byte 위치·prefix SHA-256을 저장합니다. 기록이 그대로 이어지면 같은 Aim run을 사용하고
완료한 줄을 다시 보내지 않습니다. 마지막 미완성 줄은 줄바꿈이 기록될 때까지 기다립니다.

Checkpoint 복원으로 JSONL의 이미 반영한 부분이 없어지거나 바뀌면 이전 Aim view를
`bridge_current=False`로 표시하고 새 view에 현재 유효한 로그를 처음부터 가져옵니다.
이전 기록은 보존하며 새 view에는 되돌아간 step 이후의 오래된 값이 남지 않습니다.
로그 파일이 교체됐어도 소비한 prefix가 동일하면 기존 view를 이어 씁니다.

Aim 기록 도중 프로세스가 종료된 경우에는 저장된 dirty receipt를 확인하고 새 view에서
재생합니다. 이 방식으로 부분적으로 반영된 row를 정상 기록으로 취급하지 않습니다.
Metrics Explorer에서 **`run.bridge_current == True`**로 현재 view만 선택할 수 있습니다.
현재 trainer의 상태는 run metadata의 `training.status`로 확인합니다. Aim view의 종료는
observer 연결 종료일 수 있으므로 그 자체를 100B 학습 완료로 해석하지 않습니다.
저장 정책을 바꿔 재개한 경우 실제 주기와 보관 개수는 `checkpoint_policy.checkpoint_interval`·
`checkpoint_policy.keep_checkpoints`에서 확인합니다. `run_spec.config`에는 원래 checkpoint
identity의 주기·보관 개수가 남을 수 있습니다.

## 오류와 저장 위치

Aim 설치 누락·연동 오류는 경고와 별도 로그로 알리고 학습은 계속합니다. 자동 실행한
observer는 trainer 종료 시 마지막 기록을 가져와 닫습니다. 종료 대기 상한은 15초이며
큰 backlog 등으로 이 시간을 넘으면 observer를 종료하고 standalone 재동기화를 안내합니다.
Parent가 사라진 경우에도 observer는 이를 확인해 종료합니다.

- 원본 학습 지표: `training/runs/exp20_100b_32k/metrics.jsonl`
- Aim DB: `training/aim/.aim/`
- 연동 receipt와 진단 로그: `training/aim/bridges/<source 경로 hash>.json`, `.log`

`training/aim/`, `.aim/`, `.venv`는 Git에서 제외하며 원본 JSON·JSONL은 기존 정책대로
보존합니다. Aim DB나 연동 receipt를 지워도 원본에서 다시 가져올 수 있습니다.

## 검증 범위와 공식 자료

Metric mapping, 부분 줄·재실행·로그 교체·rollback·기록 도중 실패·중복 writer·오류 격리를
검사합니다. 작은 실제 packed 데이터의 CPU 학습에서 Aim을 켜고 중단·재개한 모델·Adam·
RNG·cursor가 기존 실행과 bitwise 일치하는지도 확인합니다. 선택한 별도 환경에서는 실제
Aim 3.29.1 SDK의 저장·조회·rollback 격리도 검사합니다.
개발 환경의 SDK 검증은 Python 3.10, 학습 통합은 CPU에서 수행했으며 localhost 웹 UI의
HTTP 응답도 확인했습니다. 학습 서버의 Python 3.12·GPU에서 Aim을 켠 장기 실행이나
추가 처리량 영향까지 측정한 결과는 아닙니다.

- [Aim 설치·SDK·UI 사용법](https://aimstack.readthedocs.io/en/latest/quick_start/setup.html)
- [Aim CLI](https://aimstack.readthedocs.io/en/latest/refs/cli.html)
- [Aim 3.29.1 패키지](https://pypi.org/project/aim/3.29.1/)

## 출처와 확정 레시피

SDK는 Aim maintainers의 [Aim v3.29.1](https://github.com/aimhubio/aim/tree/v3.29.1)을
사용합니다. 별도 observer·로그 offset·rollback 시 새 view·오류 격리는 프로젝트 구현입니다.
저장·평가 주기는 학습 설정을 따릅니다. UI 그래프의 loss·처리량 출처는 trainer의 JSONL이며 Aim을 별도 측정기로
해석하지 않습니다.
