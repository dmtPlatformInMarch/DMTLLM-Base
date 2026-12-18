# Model

EXP21은 4K에서 RoPE로 학습한 뒤 8K·16K·32K에서 [YaRN](yarn.py)을 적용했습니다.
Theta 10,000과 원래 길이 4,096을 기준으로 factor 2/4/8을 사용합니다.
Q·K magnitude를 함께 조정하고 별도 sink logit을 유지합니다.
[최종 구조도](../monitoring/static/model-architecture.svg) · [YaRN 수식과 복구](../training/YARN_CONTINUATION.md) · [평가 결과](../evaluation/README.md)

[디코더 구조](ARCHITECTURE.md) · [Llama 구조와 비교](LLAMA_COMPARISON.md)

## 확정 구조

**3,212,357,280 parameters**의 dense decoder-only Transformer입니다. 28 layers,
hidden 3,072, FFN 8,192, Q/KV heads 24/8, head dimension 128, vocabulary 128,128을
사용합니다. `[local, local, local, global] × 7`의 local window는 **2,048**입니다.
Pre-RMSNorm(eps 1e-5), SwiGLU, dropout 0, RoPE theta 10,000을 사용합니다.

GQA는 [Ainslie et al. (2023)](https://arxiv.org/abs/2305.13245), RMSNorm은
[Zhang & Sennrich (2019)](https://arxiv.org/abs/1910.07467), SwiGLU는
[Shazeer (2020)](https://arxiv.org/abs/2002.05202)를 참고합니다.
층수·head 비율·local/global 주기·window는 프로젝트 선택입니다.

## 구현과 readout

- [`decoder.py`](decoder.py)의 `TrainingDecoderLM`은 reference의 parameter 이름과
  초기화 순서를 유지하며 block checkpointing과 chunked loss를 제공합니다.
- [`attention.py`](attention.py)는 가상 zero-value KV와 학습 가능한 sink score를 쓰는
  기본 `flex` 기준 경로를 보존합니다.
- [`sink_lse.py`](sink_lse.py)의 **`flex-lse`가 최종 모델의 backend**입니다.
- [`position.py`](position.py)는 Linear PI를 구현합니다. 최종 모델의 확장 방식은 [yarn.py](yarn.py)를 참고하세요.

공유 embedding과 readout은 **`output-scaled-v1`**로 고정했습니다. 입력 embedding을
재스케일하지 않고 출력 경로에만 `output_mult / width_mult`를 적용합니다. Base 384에서
target 3,072로 갈 때 width multiplier는 8, output multiplier는 **0.05**입니다.
Microsoft `MuSharedReadout`·`MuAdamW`와의 차이, 논문 및 공개 구현의 근거는
[tied readout 계약](../hparam_search/TIED_READOUT.md)에 설명합니다.

## 확정한 sink 최적화

각 layer·query head에 scalar sink logit 하나를 두어 총 **672개**를 학습합니다.
일반 attention 출력에 `sigmoid(LSE_real − sink)`를 곱하면 zero-value sink를 포함한
softmax 출력과 같습니다. [Fu et al. (2026), §4.2·Appendix B.3](https://arxiv.org/html/2602.01203v3)의
등가식을 사용하며 논문의 load-balancing auxiliary loss는 사용하지 않습니다.

프로젝트 구현은 **LSE gradient를 유지**하고 FP32에서
`exp(-softplus(sink − LSE_real))`로 gate와 곱셈을 계산한 뒤 최종 head output을 원래
dtype으로 돌립니다. Dropout 0, 같은 GQA·QK scale·causal/local mask를 사용하며
sink를 `score_mod` capture에서 분리하고 가상 KV를 제거합니다.

[Flex-LSE 수식과 검증 절차](SINK_GRADIENT_OPTIMIZATION.md)를 참고하세요.
