# 학습 모니터

학습 서버의 기존 JSONL·JSON 기록을 읽는 조회 전용 웹 대시보드입니다.
**실행 선택 메뉴 없이 현재 학습 중인 실행 한 개에 자동으로 연결합니다.**
화면에 run 이름을 표시하지 않으며, 표시 설정은 단계·X축·갱신 주기·새로고침으로 구성합니다.
높이 76px의 상단바에서 **Docs · 모델·학습 가이드**를 눌러 설계 설명으로 이동합니다.
Trainer와 W&B 기록기는 그대로 사용하며, 별도 CPU 프로세스로 실행합니다.
Torch·CUDA·W&B API·Jupyter·Node.js는 필요하지 않습니다.
HTML·CSS·JavaScript와 그래프를 로컬에서 제공하므로 외부 CDN에도 연결하지 않습니다.

## 설치와 실행

프로젝트 루트에서 기존 `.venv`에 웹 서버 의존성을 설치합니다.
이 요구사항에는 Torch 의존성이 없습니다.

```bash
uv pip install --python .venv/bin/python -r monitoring/requirements.txt
```

학습과 **같은 서버·같은 컨테이너**에서 다음처럼 실행합니다.
기본 탐색 범위인 `training/runs`에서 실제 학습 프로세스를 찾아 표시합니다.
원본 EXP21을 종료하고 YaRN 학습을 시작하면 다음 갱신에서 새 실행으로 자동 전환합니다.

```bash
.venv/bin/python -m monitoring
```

다른 위치에서 학습한다면 탐색 범위를 지정합니다.

```bash
.venv/bin/python -m monitoring \
  --runs-root /path/to/training/runs
```

특정 폴더만 허용하려면 `--run-dir training/runs/exp21_100b_32k_yarn`을 사용합니다.
반복 지정할 수도 있으며, 이는 서버의 탐색 범위만 제한합니다. 브라우저에서 run을
선택하는 기능은 없습니다. 기본 탐색은 root 자체와 그 아래 두 단계까지 수행합니다.

## 현재 학습을 찾는 기준

- Linux `/proc/locks`에서 해당 실행의 `run.lock`을 실제로 독점 보유한 프로세스를 찾습니다.
  일반 `flock`과 NFS에서 변환될 수 있는 전체 파일 POSIX write lock을 확인합니다.
- 그 프로세스가 프로젝트의 `training`, `training.main`, `training.final_main`,
  `training.yarn_main` 모듈을 `train` 명령으로 실행하는지도 확인합니다.
  프로젝트의 본학습 launcher가 이 경로를 사용합니다.
- `DMT_DYNAMO_RECOMPILE_LIMIT`를 지정한 YaRN launcher의 `python -c` 실행도
  코드 끝의 YaRN CLI 진입점과 `train` 명령을 확인하여 인식합니다.
  이 실행기 지원을 반영한 뒤에는 모니터 서버만 재시작하면 됩니다.
- 저장된 `status=running`이나 최근 파일 시각만으로 판단하지 않습니다.
  중단·완료된 기록, 죽은 프로세스의 오래된 `running` 상태,
  migration·profile·W&B 기록기는 현재 학습으로 선택하지 않습니다.
- 여러 학습이 동시에 진행 중이면 프로세스 시작 시각이 가장 최근인 실행 한 개를
  자동 표시합니다. 종료되면 남아 있는 진행 중인 학습으로 전환합니다.
- 진행 중인 학습이 없으면 대기 화면을 표시합니다. 과거 실행으로 대체하지 않습니다.
  실행이 바뀌면 이전 그래프·확대 범위를 비우고 새 실행을 읽습니다.
  이전 `?run=...` 링크도 현재 실행을 변경하지 못합니다.
- API도 현재 실행만 제공하며, 다른 실행 ID로 직접 요청해도 기록을 반환하지 않습니다.

실행 잠금은 **조회만 하며 잠금을 새로 획득하지 않습니다.** Trainer가 시작할 때 필요한
독점 잠금과 충돌하지 않으며 학습 코드를 바꾸거나 별도 heartbeat를 추가하지 않습니다.
`/proc`에서 학습 프로세스와 잠금을 볼 수 있어야 하므로 같은 Linux 서버·PID namespace에서
실행합니다. 프로세스 조회 권한이 없으면 확인 불가 또는 대기 상태를 표시합니다.
이는 GPU 작업 진행 여부나 멈춤 여부를 판정하는 기능은 아닙니다.
기준 필드는 [Linux `/proc/locks` 문서](https://man7.org/linux/man-pages/man5/proc_locks.5.html)를 따릅니다.

기본 주소는 **http://127.0.0.1:6006**입니다. 포트는 `--port 6007`처럼 바꿀 수 있습니다.
학습 서버에서 실행하고 개인 PC에서 조회한다면 PC에서 다음 터널을 연결합니다.

```bash
ssh -N -L 6006:127.0.0.1:6006 USER@TRAINING_SERVER
```

이후 PC 브라우저에서 http://127.0.0.1:6006 에 접속합니다.
서버는 학습과 별도 터미널 또는 별도의 tmux 세션에서 실행합니다.
모니터를 종료해도 학습은 계속 진행합니다.

## 데이터 없이 화면 확인

현재 프로젝트에 본학습 로그가 없어도 예시 화면을 확인할 수 있습니다.

```bash
.venv/bin/python -m monitoring --demo
```

예시 모드만 실제 학습 프로세스 확인을 생략합니다. 예시는 임시 폴더에 생성하고 종료 시 정리합니다.
화면과 API에 **DEMO · 예시 데이터**라고 표시하며 실제 학습 로그와 섞지 않습니다.
이미 서버를 실행 중이면 `--port 6007`을 함께 사용합니다.

## 화면과 조작

그래프·수치·표를 중심으로 한 분석 도구 형태입니다. 요약 지표·context 단계·그래프의
기존 배치를 유지하면서 부드러운 배경, 둥근 패널, 은은한 그림자로 구획을 나눕니다.
주요 수치는 크게 표시하고 숫자 폭을 일정하게 맞추며, 선택한 탭과 현재 context 단계는
옅은 강조색으로 구분합니다. 운영체제의 밝은·어두운 테마를 자동으로 따르며
외부 글꼴이나 디자인 라이브러리는 불러오지 않습니다.
현재 학습의 자동 감지와 전환은 화면에 이름을 표시하지 않고 내부적으로 수행합니다.

- **전체 현황:** 진행률, 누적 토큰, 최근 train·4K validation loss, 처리량,
  context 단계별 진행 상태, train loss, 4K·확장 context 평가를 표시합니다.
- **언어별 평가:** 그룹·context·단계를 선택하여 추세와 최근 평가값을 확인합니다.
  변화량은 같은 그룹·단계·context의 이전 평가와 비교합니다.
- **학습·운영 상태:** base·parameter group별 LR, clipping 전 gradient norm,
  sink logit 범위·gradient norm, 최대 GPU 메모리 기록, checkpoint 인덱스와
  YaRN 단계 진입점의 저장 메타데이터를 표시합니다.

기본 갱신 주기는 20초이며 30초·60초·수동으로 바꿀 수 있습니다.
X축은 실제 학습 step 또는 누적 토큰입니다. W&B 내부 history step은 사용하지 않습니다.
그래프 위에 마우스를 올리면 값과 해당 기록의 X축 위치를 확인합니다.
드래그하면 모든 그래프에 같은 표시 범위를 적용하며,
더블클릭 또는 `범위 초기화`로 전체 구간으로 돌아갑니다.
Train loss는 원본과 선택한 개수의 기록에 대한 이동평균을 함께 표시합니다.
단계별로 이동평균과 곡선을 구분하며 validation은 평활화하지 않습니다.
화면은 좁은 브라우저에서도 한 열로 표시합니다.

## Docs: 모델과 학습 설계

상단의 **Docs** 버튼 또는 **http://127.0.0.1:6006/docs**로 들어갑니다.
학습 모니터로 돌아오는 링크와 절별 목차를 제공하며 모바일에서도 읽을 수 있습니다.
Docs는 현재 실행을 선택하거나 학습을 제어하지 않는 정적 설명 페이지입니다.
진행 중인 실행이 없어도 읽을 수 있고, 별도 JavaScript·외부 CDN·글꼴은 사용하지 않습니다.
새 `/docs` 경로를 반영하려면 업데이트 후 모니터링 서버만 다시 실행합니다.
학습 프로세스는 계속 실행해도 됩니다.

문서의 기준은 **2026-10-23 현재 구현과 EXP21 YaRN 설정**입니다. 이전 Linear PI 계획을
그대로 옮기지 않고 `training/yarn_config.py`의 확장 설정까지 반영합니다.
학습 완료를 표시하는 페이지가 아니며 실시간 진행 상태는 모니터에서 확인합니다.

- 프로젝트 목표와 tokenizer·모델 사양을 설명합니다. 상단의 **다국어와 코드를 함께 다룹니다**
  절에 현재 학습 데이터의 자연어 15개를 언어명·코드 태그로 표시하며, 프로그래밍 언어는
  **code — Python, JavaScript, TypeScript, Java, C/C++ 등**으로 묶어 표시합니다.
- Hybrid Attention, GQA, zero-value sink, μP·Tied readout, YaRN의 적용 이유를 설명합니다.
- Flex-LSE에서 일반 attention 출력과 LSE gate를 결합하는 방식과 역전파 경로를 설명합니다.
- 전체 모델·단일 Decoder block과 실제 LSE sink 계산을 별도의 SVG 구조도로 제공합니다.
  입력/출력 Tied 관계, 출력 경로 Scaling, residual, Q·K 위치 적용을 표시합니다.
- 77B/4B/6B/13B 예산, 1M 배치, 정밀도·재계산, 평가·저장 정책과 지표 해석을 설명합니다.
- 해당 설명 옆과 참고 문헌에 논문·공식 구현 링크를 둡니다.

설계가 바뀌면 `static/docs.html`과 두 SVG를 함께 갱신합니다. SVG는 직접 제공하는 벡터
그림이며 다운로드하거나 확대할 수 있습니다. 작은 화면에서는 그림 영역만 좌우로 이동합니다.
구조도는 `model/decoder.py`, `model/sink_lse.py`, `model/yarn.py`,
`hparam_search/model.py`와 EXP21 reference·YaRN 설정을 대조했습니다.
기존 `model/architecture_exp21.svg`는 Linear PI 당시의 기록으로 두고, Docs에는 현재 YaRN
경로를 설명하는 별도 그림을 사용합니다. 모델·trainer의 실행 코드는 변경하지 않습니다.

## 지표 해석

- 계획과 예산은 해당 실행의 `state.json` 안에 저장된 `run_spec.plan`을 사용합니다.
  현재 저장소의 EXP21 기본값을 과거 실행에 덮어씌우지 않습니다.
- Train과 validation은 별도 이벤트입니다. 같은 step의 두 이벤트를 모두 보존하며,
  평가가 없는 시점을 0으로 채우지 않습니다. 4K와 8K·16K·32K 평가를 구분합니다.
  공통 4K 평가라도 확장 단계의 RoPE 설정은 달라질 수 있습니다.
- 처리량은 최근 최대 50개 기록을 update 수로 가중한 조화평균입니다.
  Train update 시간만 반영하며 평가·checkpoint 저장·export 시간은 제외합니다.
  `현재 단계 잔여 연산`도 같은 기준의 추정이며 전체 완료 예상 시간이 아닙니다.
  새 단계에서 처리량이 아직 기록되지 않았다면 추정하지 않습니다.
- `elapsed_seconds`는 현재 trainer 프로세스의 경과 시간입니다.
  재개 시 초기화되므로 전체 실험의 누적 실행 시간으로 사용하지 않습니다.
- GPU 메모리는 현재 프로세스 시작 이후의 **peak**입니다. 현재 VRAM 사용량이나
  GPU utilization은 기존 로그에 없으므로 표시하지 않습니다.
- Sink logit은 음수도 정상적으로 허용합니다. 현재 로그에는 전체 최솟값·최댓값과
  gradient norm만 있어 실제 sink 확률이나 head별 heatmap은 계산하지 않습니다.
- 상태 배지는 감지된 학습 프로세스의 실행 상태를 표시하며, 운영 상태 탭에는 저장된
  trainer 상태를 별도로 표시합니다. 비정상 종료 뒤에 이전 `running` 기록이 남아도
  실행 잠금이 사라지면 다음 갱신에서 대기 화면으로 전환합니다.
  평가·저장·컴파일 중 로그가 뜸해지는 것만으로 학습 중단을 판정하지 않습니다.
- Checkpoint는 작은 JSON 메타데이터만 조회합니다. 가중치 파일의 존재·무결성이나
  실제 재개 가능성을 검증하는 화면은 아닙니다.

## 읽기 전용과 접근 범위

서버는 조회용 GET API와 고정된 화면 파일만 제공합니다.
임의 경로·원본 state 전체·`.env`·모델 가중치를 내려주는 기능과
학습 시작·중단·설정 수정 기능은 없습니다. 로그는 읽기 모드로만 엽니다.
설정된 run 바깥을 가리키는 로그·메타데이터 symlink는 읽지 않습니다.

기본 바인딩은 localhost이며 SSH 터널을 전제로 합니다.
이 서버 자체에는 로그인·TLS 기능이 없습니다.
공유하려면 인증이 있는 reverse proxy와 함께 운영합니다.
`--host 0.0.0.0`을 사용할 때는 proxy의 실제 Host를
`--allow-host monitor.example.com`처럼 명시합니다.
HTTP Host 허용 목록은 사용자 인증을 대신하지 않습니다.

OS 수준에서도 읽기 전용으로 제한하려면 별도 계정이나 컨테이너의 읽기 전용 mount를
사용합니다. 선택한 실행 폴더와 모든 상위 디렉터리에 읽기·탐색 권한이 필요합니다.
현재 학습 계정으로 실행하면 프로그램은 읽기만 하지만 그 계정의 기존 쓰기 권한이
제거되는 것은 아닙니다. `.env`를 읽거나 W&B 인증 정보를 전달할 필요는 없습니다.

## 처리 방식과 한계

자동 감지한 실행의 로그를 처음에 메모리로 읽고 이후에는 추가된 완전한 줄만 읽습니다.
쓰는 도중인 마지막 줄은 다음 갱신에서 처리합니다. 파일 교체·축소 및 읽은 경계의
변경을 감지하면 캐시를 다시 만들며, 같은 크기로 다시 쓴 로그도 다시 읽습니다.
정상 trainer의 resume처럼 원자적으로 교체한 로그를 지원합니다.
임의 편집으로 파일 중간만 고친 뒤 앞뒤를 유지하며 늘린 경우까지 전체 해시로
감시하지는 않습니다. 이 경우 모니터를 재시작합니다.
손상된 줄은 건너뛰고 화면에 개수를 표시합니다.

정규화한 scalar 기록은 선택한 실행별 메모리 캐시에 유지하며 별도 DB는
만들지 않습니다. API는 기본적으로 곡선당 최대 1,200개 점을 반환합니다.
큰 곡선은 구간별 최솟값·최댓값과 양 끝을 남기므로 단순 간격 추출보다 spike를
보존하기 쉽습니다. 확대할 때 해당 범위에서 다시 추출합니다.
접속자가 요청한 scalar 응답만 전달하고 checkpoint·dataset은 읽지 않습니다.

## 테스트

학습 코드·GPU 없이 실행하는 unittest를 제공합니다.

```bash
uv pip install --python .venv/bin/python -r monitoring/requirements-dev.txt
.venv/bin/python -m unittest discover -s monitoring/tests -v
```

이어 쓰기·불완전한 줄·resume 시 파일 교체·축소·재작성, train/validation·context·그룹
분리, 같은 step의 재기록, 이동평균의 단계 구분, spike 보존과 응답 크기,
경로 접근 제한, 조회 전후 원본 보존, 예시 데이터의 API를 확인합니다.
실행 잠금 기반 자동 연결, 오래된 `running` 기록 제외, 실행 시작·종료·전환,
migration/profile 제외, 복수 활성 실행의 선택 기준, 과거 실행 API 차단도 검사합니다.

## 파일 구성

```text
monitoring/
├── __main__.py         # 실행 옵션과 서버 시작
├── server.py           # 조회 전용 API와 고정 화면 제공
├── logs.py             # 증분 로그 읽기·정규화·요약·곡선 추출
├── demo.py             # 실제 학습과 구분한 임시 예시 데이터
├── requirements.txt
├── requirements-dev.txt
├── static/
│   ├── index.html
│   ├── style.css
│   ├── app.js          # 외부 라이브러리 없는 SVG 그래프·필터·자동 갱신
│   ├── docs.html       # 모델·학습·기법 설명과 참고 문헌
│   ├── docs.css        # Docs 레이아웃과 반응형 스타일
│   ├── model-architecture.svg  # 전체 모델·단일 block
│   └── sink-attention.svg      # 실제 LSE gate 계산
└── tests/
    └── test_monitoring.py
```
