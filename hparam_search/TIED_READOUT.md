# Tied embedding에서 사용하는 μP readout

## 결정

이 프로젝트의 tied LM head는 PyPI `mup==1.0.0`의 `MuSharedReadout`을 직접 사용하지
않습니다. 입력 embedding과 출력 projection은 하나의 parameter를 공유하지만, μP의
width scaling은 출력 경로에만 적용합니다.

다음 기호를 사용합니다.

- `E`: `[vocab_size, d_model]` 형태의 공유 token embedding
- `h`: final normalization을 지난 hidden state
- `m_d = d_model / base_d_model`: width multiplier
- `alpha_in`: 설정의 `input_mult`
- `alpha_out`: 설정의 `output_mult`

입력과 출력은 다음과 같이 계산합니다.

```text
x_0    = alpha_in * embedding(input_ids, E)
logits = linear((alpha_out / m_d) * h, E)
```

`1 / m_d`는 모델 폭에 따라 결정되는 μP 규칙이고 `alpha_out`은 proxy search에서
탐색해 target 모델로 이전하는 width-independent multiplier입니다. Vocabulary 크기는
이 scale에 직접 넣지 않으며 proxy와 target에서 같은 vocabulary를 사용합니다.

현재 구현 식별자는 `output-scaled-v1`입니다. 이 값은 search 설정과 결과 JSON에
포함되므로, 이전 `MuSharedReadout` 결과를 새 구현의 resume state로 사용할 수 없습니다.

## Microsoft 구현을 직접 사용하지 않는 이유

`MuSharedReadout`은 `set_base_shapes()`가 호출될 때 공유 weight에
`sqrt(width_mult)` 재스케일링을 적용합니다. Untied output weight에서는 readout을
재파라미터화하는 방법이지만, tied 모델에서는 같은 parameter가 입력 embedding이기도
합니다. 그 결과 입력 embedding의 크기까지 width와 함께 증가합니다.

이 저장소의 기존 coordinate check에서도 embedding 좌표가 384, 768, 1,536 width에서
대략 `0.798 -> 1.13 -> 1.59`로 증가했습니다. 이는 `sqrt(width_mult)`에 해당하는
약 `+0.5` slope입니다. Microsoft 저장소에도 같은 동작과 tied embedding 초기화 규칙의
충돌을 다룬 공개 이슈가 남아 있습니다.

- Microsoft `MuSharedReadout` 안내:
  <https://github.com/microsoft/mup/blob/main/README.md>
- 공유 weight 재스케일링 이슈:
  <https://github.com/microsoft/mup/issues/55>

## 구현 근거

출력의 `1 / width_mult`는 μP readout의 원래 width 규칙입니다. Tied LLM에서는 공유
embedding의 초기화를 width와 무관하게 유지하고 출력 계산 직전에 이 multiplier를
적용하는 공개 구현들이 있습니다.

- GPT-NeoX는 tied logits를 계산하기 전에 hidden state를 공유 embedding weight의
  `width_mult()`로 나눕니다.
  <https://github.com/EleutherAI/gpt-neox/blob/main/megatron/model/gpt2_model.py>
- EleutherAI `nanoGPT-mup`은
  `alpha_output * hidden / width_mult`를 tied LM head에 전달합니다.
  <https://github.com/EleutherAI/nanoGPT-mup/blob/master/model.py>
- Sparse μPar도 unembedding을
  `alpha_output * X_L * W_emb^T / width_mult`로 정의합니다.
  <https://papers.neurips.cc/paper_files/paper/2024/file/3b6aaffec941f98930753fa6d6de7263-Paper-Conference.pdf>

따라서 이 구현은 μP 출력 규칙을 바꾸는 것이 아니라, shared parameter의 입력 역할이
`MuSharedReadout` 재스케일링의 영향을 받지 않도록 출력 연산에 scaling을 격리합니다.

## 초기화와 optimizer 계약

공유 embedding에는 다음 규칙을 적용합니다.

- 초기화 분산은 width와 무관하게 유지합니다.
- `set_base_shapes()`는 `infshape`만 부여하며 공유 weight 값을 변경하지 않습니다.
- embedding learning rate는 base learning rate를 유지합니다.
- hidden matrix만 AdamW learning rate를 `1 / width_mult`로 조정합니다.
- tied readout은 zero initialization을 사용하지 않습니다.
- checkpoint load 뒤 `set_base_shapes(..., rescale_params=False)`를 호출합니다.

최종 모델에도 같은 규칙을 적용합니다.
Proxy와 target의 입력·출력 scaling 및 optimizer 그룹을 같은 규칙으로 유지합니다.

## 공유 임베딩의 weight decay 정책

새 proxy 튜닝에서는 `embedding_weight_decay=0.0`을 명시해 공유 embedding/readout을
decay에서 제외합니다. Attention·FFN 행렬은 `weight_decay=0.1`, RMSNorm·sink는 0을
유지합니다. Tied 구성은 하나의 parameter에 입력·출력 gradient를 합치므로 optimizer에도
한 번만 등록합니다. 두 역할에 각각 다른 decay를 부여하거나 tied라는 이유로 계수를
절반으로 줄이지 않습니다.

[`optimizer_policy.py`](optimizer_policy.py)는 기존 μP 그룹 생성 후 공유 parameter만
분리하며 LR·weight 값·`infshape`는 바꾸지 않습니다. 생략 또는 `null`은 기존 decay를
유지하고, untied 모델에서는 입력 embedding만 override하며 출력 행렬은 기존 정책을
유지합니다.

## 검증 항목

- 입력과 label은 하나의 token stream을 한 칸 이동한 causal next-token pair입니다.
- `set_base_shapes()` 전후의 공유 embedding 값이 같습니다.
- 공유 embedding과 readout이 같은 `Parameter`입니다.
- width multiplier가 각각 1, 2, 4이고 출력 scale은
  `alpha_out`, `alpha_out/2`, `alpha_out/4`입니다.

## 인용과 원 구현과의 차이

폭 규칙의 출처는 Yang et al.의 [Tensor Programs V](https://arxiv.org/abs/2203.03466v2)입니다.
Microsoft [layer.py](https://github.com/microsoft/mup/blob/main/mup/layer.py)의
`MuSharedReadout`은 `MuReadout`의 weight 재스케일링을 상속합니다. 이 과정의
`sqrt(width_mult)`는 단순한 `sqrt(d_model)`과 구분하며, 이를 모든 용도에서의 구현
오류로 단정하지 않습니다. 본 embedding 초기화 계약과 맞추기 위해 출력 경로에만
scaling을 적용하는 방식을 채택했습니다.

본 `build_muadamw()`는 `infshape`에서 hidden matrix LR를 조정한 뒤 PyTorch AdamW를
구성합니다. PyPI `MuAdamW`를 그대로 호출하지 않으며 width에 따라 decay 계수를
추가 변환하지 않습니다. Embedding decay 0은 별도 정책입니다. AdamW의 출처는
[Loshchilov & Hutter](https://arxiv.org/abs/1711.05101), embedding 제외의 경험적 참고는
[OLMo 2 §3.4.2](https://arxiv.org/html/2501.00656v3#S3.SS4.SSS2)와
[SmolLM3](https://huggingface.co/blog/smollm3)입니다.

Head dimension 128은 width family 전체에서 고정합니다. 따라서 attention scale을
width와 함께 바꾸지 않습니다. 이는 head dimension까지 키우는 μP Transformer의
규칙을 그대로 복사한 구성과 구분합니다. 이 문서는 원 논문·공식 패키지와 본 프로젝트
구현의 차이를 기록하며, 새로운 μP 정리나 100B 전 구간의 최적성 증명을 주장하지 않습니다.
