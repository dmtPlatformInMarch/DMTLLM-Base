# Scripts

## NGC 아닌 Linux 환경

일반 Linux/WSL2 또는 NGC가 아닌 GPU 클라우드에서 사용하는 설치 경로입니다.
Python 3.12를 기준으로 일반 venv를 만들고, 사용할 GPU·드라이버에 맞는 Torch wheel을
먼저 설치합니다. Linux의 `fcntl`·`/proc`를 사용하므로 Windows에서는 WSL2를 사용합니다.
NGC의 시스템 Torch를 상속하는 기존 환경에는 아래 requirements를 적용하지 않습니다.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip

# NVIDIA CUDA 12.8 wheel 예시: 드라이버가 지원하는 wheel을 선택합니다.
python -m pip install torch==2.10.0 torchvision==0.25.0 \
  --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r requirements.txt
```

CUDA 버전별 명령은 [PyTorch 설치 안내](https://pytorch.org/get-started/previous-versions/)를 확인하세요.

## NGC 환경

컨테이너의 PyTorch를 유지하려면 시스템 Python과 uv를 사용할 수 있는 환경에서 아래 명령을 실행합니다. 기존 학습 환경이 있으면 설정 단계를 생략하고 `DMT_VENV_PATH`로 해당 환경을 지정할 수 있습니다.

```bash
bash scripts/setup_hparam_search_ngc.sh
bash scripts/run_pretraining_yarn_ngc.sh describe
```

## 실행 경로

- 작은 모델로 저장과 재개를 확인하려면 `bash scripts/run_tiny_pretraining.sh`를 실행합니다.
- TXT·JSONL을 패킹하거나 자체 데이터로 학습하려면 [데이터 가이드](../training/CUSTOM_DATA.md)를 따르세요.
- 전체 레시피의 준비와 학습은 [실행 가이드](../training/README.md)에 있습니다. NGC용 YaRN 실행기는 `DMT_YARN_CONFIG`로 설정 경로를 받습니다.
- [μP 탐색](../hparam_search/README.md)과 [sink 검증](../model/SINK_GRADIENT_OPTIMIZATION.md)은 모델 설정이나 커널을 변경할 때 사용합니다.
- [모니터](../monitoring/README.md), [W&B](../training/WANDB_TRACKING.md), [Aim](../training/AIM_TRACKING.md)은 선택 사항입니다.

## 처리량 확인

학습 순서가 준비되면 새 환경에서 각 단계의 메모리와 처리량을 측정하세요.

```bash
python -m training.yarn_main profile-mixed --stage extend8k --device cuda
python -m training.yarn_main profile-mixed --stage extend16k --device cuda
python -m training.yarn_main profile-mixed --stage extend32k --device cuda
```

별도 Linear PI 사전 점검 도구인 `training.preflight`에서 소요 시간을 추정할 때는 직접 측정한 4K 초당 토큰 수와 사용 가능한 일수를 각각 `--baseline-tps`, `--available-days`로 지정하세요. 둘 중 하나라도 없으면 시간 추정은 생략합니다.
