# 텍스트 생성 데모

저장소 루트에서 실행한 뒤 [로컬 데모](http://127.0.0.1:8000)를 엽니다.
모델 코드를 검토한 로컬 Transformers 폴더를 사용합니다.

```bash
python -m pip install torch==2.10.0 -r hf_export/requirements.txt -r demo/requirements.txt
python -m demo --hf-model hf_export/outputs/DMTLLM --trust-remote-code --device cuda
```

Hub 가중치가 공개되면 검토한 전체 커밋 SHA를 `DMT_REVISION`에 설정합니다.

```bash
python -m demo --hf-model DMTLabs-AI/DMTLLM --revision "$DMT_REVISION" --trust-remote-code
```

직접 학습한 네이티브 YaRN export는 학습 환경에서 다음 명령으로 엽니다.

```bash
python -m pip install -r demo/requirements.txt
python -m demo --model training/runs/exp21_100b_32k_yarn/exports/extend32k
```

화면에서 프롬프트, 최대 생성 토큰, Sampling/Greedy, temperature, top-p, top-k,
repetition penalty, seed를 조절합니다. Seed를 비우면 무작위 샘플링을 사용합니다.
샘플링 기본값은 temperature 0.8, top-p 0.95, top-k 64, repetition penalty 1.0이며 seed는 빈칸입니다.
Seed를 입력하지 않으면 무작위로 샘플링하고, 숫자(0 포함)를 입력하면 해당 시드를 사용합니다.
생성된 부분만 결과 영역에 표시하고, API는 prompt를 포함한 `full_text`도 반환합니다.
Greedy에서는 temperature·top-p·top-k·seed를 사용하지 않습니다. 반복 억제는 두 방식 모두에
적용하며 prompt의 토큰도 포함합니다. `top-p=1`, `top-k=0`, `repetition-penalty=1`은
각각의 필터·억제를 끕니다. 같은 seed도 다른 장치·정밀도에서는 결과가 달라질 수 있습니다.

네이티브 경로에서 GPU의 가중치 dtype은 기본적으로 export 정밀도를 따릅니다. `--precision fp32` 또는
`--precision fp16`로 바꾸거나 `--attention-backend reference`로 독립 attention을
사용할 수 있습니다. CPU는 `--device cpu`를 사용하며 기본 FP32로 로드합니다.
모델을 바꾸려면 서버를 종료하고 다른 `--model` 경로로 다시 시작합니다.

모델은 서버에 계속 상주하고, 생성 요청은 한 번에 하나만 실행합니다. 다른 요청이 실행 중이면
409로 거부하므로 브라우저 탭을 늘려도 GPU에 동시 추론이 쌓이지 않습니다.
서버의 기본 요청당 최대 생성 길이는 512 tokens이며 `--max-new-tokens 1024`처럼 바꿀 수
있습니다(최대 4096). 입력과 생성 토큰의 합은 모델 context를 넘을 수 없습니다.
Transformers는 KV cache를 사용하고 네이티브 생성은 매번 전체 입력을 계산합니다. 첫 요청은 커널 컴파일로
오래 걸릴 수 있고, 결과는 생성 완료 후 표시합니다. 브라우저를 닫아도 진행 중인 요청이
즉시 취소되지는 않습니다.

화면의 VRAM은 PyTorch allocated·peak allocated이며 전체 장치 사용량과 다릅니다.
응답 API의 reserved는 allocated를 포함하는 allocator pool입니다. 프롬프트와 결과는
메모리에서 처리하며 별도 파일이나 DB에 저장하지 않습니다.

localhost에만 바인딩하려면 `--host 127.0.0.1`을 지정하고 SSH 터널로 접속합니다.

```bash
ssh -N -L 8000:127.0.0.1:8000 USER@GPU_SERVER
```

이 서버에는 인증 기능이 없습니다. 기본 바인딩은 127.0.0.1입니다.
허용할 Host를 제한하려면 `--allow-host demo.example.com`을 지정합니다. 공개 서비스 배포용은 아닙니다.
`uvicorn`의 reload나 다중 worker로 실행하면 모델을 중복 로드할 수 있으므로 제공 CLI를 사용합니다.

테스트는 GPU·가중치 없이 API 입력 검증·동시 요청 거부·실패 뒤 재요청을 확인합니다.

```bash
python -m pip install -r demo/requirements-dev.txt
python -m unittest discover -s demo/tests -v
```
