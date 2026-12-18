# DMTLLM 3.21B Base · 32K

[DMTLabs-AI/DMTLLM](https://huggingface.co/DMTLabs-AI/DMTLLM) · [English](README-en.md) · [Model card](MODEL_CARD.md)

DMTLLM은 **15개 언어와 코드를 포함한 약 100B 토큰으로 처음부터 학습한 32.1억 파라미터 언어 모델**입니다. 문장이나 코드의 앞부분을 주면 다음 내용을 이어 씁니다. 채팅 템플릿 없이 일반 텍스트를 입력하며, 입력과 출력은 합쳐서 최대 32,768토큰입니다.

| 하고 싶은 일 | 시작할 곳 | 준비물 |
|---|---|---|
| 학습 흐름 확인 | [학습과 체크포인트 재개 실습](#학습과-체크포인트-재개-실습) | Python 3.12, CUDA 지원 GPU |
| 문장 이어 쓰기 | [Python 예제](#텍스트-생성) 또는 [웹 데모](demo/README.md) | Transformers 배포본 |
| 모델 구현 살펴보기 | [구조 설명](model/ARCHITECTURE.md)과 [디코더](model/decoder.py) | 소스 코드 |
| 내 데이터로 학습 | [패킹·학습 설정 생성](training/CUSTOM_DATA.md) | TXT 또는 JSONL 학습·검증 파일과 토크나이저 |
| 전체 규모 사전학습 실행 | [학습 가이드](training/README.md)와 [데이터 형식](data/PACKED_DATASET_FORMAT.md) | 설계와 일치하는 패킹 데이터, 토크나이저, GPU |
| 성능 측정 또는 모델 변환 | [벤치마크](evaluation/README.md)와 [변환·검증](hf_export/README.md) | 각 도구에 맞는 모델 파일 |

## 학습과 체크포인트 재개 실습

CUDA를 지원하는 NVIDIA GPU가 있는 Linux 환경에서 저장소 루트를 기준으로 실행합니다. 소형 모델과 합성 데이터를 사용하므로 가중치나 코퍼스를 따로 받을 필요가 없습니다. 아래는 CUDA 12.8용 PyTorch 설치 예시입니다.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.10.0 torchvision==0.25.0 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r requirements.txt
bash scripts/run_tiny_pretraining.sh
```

[실습 스크립트](scripts/run_tiny_pretraining.sh)는 첫 업데이트에서 저장하고 다시 시작해 네 단계를 마칩니다. 마지막에 `Training complete: 8 updates, 2048 targets`가 나오면 성공입니다. 함께 출력된 폴더에서 `metrics.jsonl`로 손실을, `exports/`로 단계별 모델을 확인하세요. 실습 문맥 길이는 각각 **4·8·16·32토큰**입니다.

## 텍스트 생성

Git에는 모델 가중치가 포함되지 않습니다. `model.safetensors`, 토크나이저, 설정과 커스텀 Python 파일이 들어 있는 Transformers 배포본을 `hf_export/outputs/DMTLLM`에 놓거나 아래 `model_id`를 실제 폴더로 바꾸세요. 직접 학습했다면 [단계별 export 변환 방법](hf_export/README.md)을 따르세요.

`trust_remote_code=True`는 배포본의 Python 코드를 실행합니다. 사용할 버전의 [설정 코드](hf_export/configuration_dmtllm.py)와 [모델 코드](hf_export/modeling_dmtllm.py)를 먼저 검토하세요.

```bash
python -m pip install torch==2.10.0 -r hf_export/requirements.txt
```

```python
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

model_id = "hf_export/outputs/DMTLLM"
tokenizer = AutoTokenizer.from_pretrained(
    model_id,
    trust_remote_code=True,
    fix_mistral_regex=False,  # Preserve DMTLLM's original tokenization.
)
model = AutoModelForCausalLM.from_pretrained(
    model_id,
    dtype="auto",
    device_map="auto",
    trust_remote_code=True,
).eval()

prompt = "인공지능은 데이터를 바탕으로"
inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
with torch.inference_mode():
    output = model.generate(
        **inputs,
        max_new_tokens=64,
        do_sample=True,
        temperature=0.8,
        top_p=0.95,
        top_k=64,
    )

continuation = output[0, inputs["input_ids"].shape[1]:]
print(tokenizer.decode(continuation, skip_special_tokens=True))
```

예제는 새로 생성한 부분만 출력합니다. Hub에서 직접 읽으려면 가중치가 포함된 버전을 확인한 뒤 `model_id = "DMTLabs-AI/DMTLLM"`으로 바꾸고 두 로더의 `revision`에 검토한 커밋의 전체 SHA를 동일하게 지정하세요.

## 모델 구조와 사전학습

최근 2,048토큰을 보는 로컬 층 3개와 이전 문맥 전체를 보는 글로벌 층 1개를 한 묶음으로 총 7회 반복합니다. 28개 층 모두 GQA를 사용하며 쿼리 헤드 24개가 KV 헤드 8개를 공유합니다. 각 쿼리 헤드는 [값이 0인 attention sink](model/sink_lse.py)의 점수를 학습해 실제 토큰에 배분할 어텐션 비중을 조절합니다. [토크나이저](tokenizer/README.md)는 어휘 128,128개의 바이트 단위 BPE입니다.

최종 학습 실험인 EXP21은 NVIDIA B200 한 장에서 BF16 자동 혼합 정밀도와 μP 학습률을 적용한 AdamW를 사용했습니다. 업데이트 한 번에 1,048,576개 토큰을 예측하며, 8K부터는 긴 문맥과 4K 문맥을 예측 토큰 수 기준 75 대 25로 섞습니다.

![DMTLLM hybrid attention, learnable zero-value sinks and μP readout](monitoring/static/model-architecture.svg)

| Stage | Context | Position | Budget | Updates |
|---|---:|---|---:|---:|
| `base4k` | 4,096 | RoPE | 77B | 73,432 |
| `extend8k` | 8,192 | YaRN ×2 | 4B | 3,815 |
| `extend16k` | 16,384 | YaRN ×4 | 6B | 5,722 |
| `extend32k` | 32,768 | YaRN ×8 | 13B | 12,398 |

`python -m training.yarn_main describe`로 실제 학습 계획을 확인할 수 있습니다. [학습 가이드](training/README.md)에서 데이터 준비, GPU 실행, 모니터링과 복구 방법을 설명합니다. 기본 설정은 원본 데이터 목록의 해시를 검증하며, 원본 코퍼스와 학습 재개용 체크포인트는 배포하지 않습니다.

## 주요 평가 결과

최종 95,367스텝에서 총 99,999,547,392개 토큰을 예측한 모델을 네이티브 BF16 어댑터와 lm-eval 0.4.12로 평가했습니다. 실행 명령과 검증 손실은 [평가 가이드](evaluation/README.md)에 정리했습니다.

| Benchmark | Metric | Shots | Questions | Score (%) |
|---|---|---:|---:|---:|
| HellaSwag | `acc_norm` | 0 | 10,042 | 44.66 |
| PIQA | `acc` | 0 | 1,838 | 68.34 |
| ARC-Easy | `acc` | 0 | 2,376 | 53.07 |
| MMLU | `acc` | 5 | 14,042 | 24.47 |

DMTLLM은 지시 튜닝을 거치지 않은 Base 모델입니다. 자세한 [평가 결과](MODEL_CARD.md#evaluation)와 [모델의 한계](MODEL_CARD.md#limitations)는 모델 카드를 참고하세요.

학습에 사용한 데이터셋과 이용 조건은 [모델 카드의 출처 표기](MODEL_CARD.md#training-data-attribution)를 참고하세요.

## 라이선스

DMTLLM 3.21B Base의 소스 코드와 모델 가중치에는 [Apache-2.0](LICENSE)이 적용됩니다.
