# Llama와 EXP21의 공통점 및 차이

**2026-10-23 안내:** 아래 비교 이미지의 context 항목은 기존 Linear PI 설계입니다.
최종 EXP21은 4K 학습 후 [YaRN으로 확장](../training/YARN_CONTINUATION.md)했습니다.

2026-10-22에 Meta의 모델 카드와 Meta-PyTorch 공개 구현을 확인했습니다.
비교 기준은 동급의 **Llama 3.2 3B Base 원본 모델**과 현재 **DMT EXP21 설계**입니다.
Llama의 세대·크기별 구성은 다르므로 이 비교를 Llama 전체에 일반화하지 않습니다.

![Llama 3.2 3B와 EXP21 비교](llama_comparison_exp21.png)

리포트용 [PNG](llama_comparison_exp21.png)와 확대용 [SVG](llama_comparison_exp21.svg)를
제공합니다. 현재 모델의 순전파 경로는 [모델 구조도](ARCHITECTURE.md)에 있습니다.

## 공통 골격

두 모델 모두 약 3.21B 규모로 28 layers, hidden 3,072, FFN 8,192,
GQA Q/KV heads 24/8, head dimension 128을 사용합니다. Pre-RMSNorm·SwiGLU·RoPE·
Tied embedding/readout과 bias-free projection도 공통입니다.
따라서 **Tied와 GQA 자체를 EXP21만의 변경점으로 세지 않습니다.**
[Llama 3.2 builder][S2], [구성 요소][S3], [SwiGLU 계산][S7]에서 확인합니다.

## 구조와 출력 계산의 차이

| 항목 | Llama 3.2 3B 공개 구성 | EXP21 구현 |
|---|---|---|
| Attention 범위 | 28층 모두 Global causal attention [S3], [S4] | `[Local, Local, Local, Global] × 7`, Local window 2,048 |
| Attention sink | 별도의 learnable zero-value sink parameter가 없는 일반 attention [S3], [S4] | Query head마다 sink logit 1개, 전체 672개. `flex-lse`의 FP32 gate와 LSE gradient를 유지합니다. |
| Tied readout | 공개 `TiedLinear`는 `h W_Eᵀ`를 계산합니다. [S3], [S5] | `(α · h) W_Eᵀ`, `α = output_mult / width_mult = 0.05 / 8 = 0.00625`. 입력 Scaling은 1입니다. |
| RoPE·context | Theta 500,000, 주파수별 Llama3 Scaling, 공개 context 131,072 [S1], [S2], [S6] | Theta 10,000, linear PI factor 1/2/4/8로 4K→8K→16K→32K를 학습하는 계획 |

Local layer는 최근 2,048토큰으로 참조 범위를 제한하며 Global layer가 긴 범위의 연결을
담당합니다. 이는 연산 범위를 조절하는 설계입니다. 동일 조건의 Llama 대비 처리량이나
품질 개선 배율을 측정한 결과로 해석하지 않습니다.

Zero-value sink는 어떤 실제 value에도 attention 확률 전체를 배분할 필요가 없도록
하는 선택지를 추가합니다. 별도의 입력 토큰이나 물리적인 K/V 캐시 항목을 늘리지 않습니다.
Learnable sink parameter와 자연적으로 특정 토큰에 attention이 모이는 현상은 구분합니다.
수식과 검증은 [sink 최적화 기록](SINK_GRADIENT_OPTIMIZATION.md)을 따릅니다.

μP는 readout의 출력 Scaling 외에 hidden matrix의 optimizer LR 규칙과 초기화 계약도
포함합니다. EXP21은 작은 proxy에서 선택한 값을 같은 규칙으로 target에 적용합니다.
공개 추론 코드에 프로젝트의 μP 경로가 없다는 사실만으로 Meta 내부의 전체 optimizer·
튜닝 과정을 단정하지 않습니다. [Tied readout 계약](../hparam_search/TIED_READOUT.md)을 따릅니다.

## 학습 방식과 지원 목표의 차이

Llama 3.2의 공식 설명은 pruning 이후 큰 모델의 logits를 사용하는 distillation을
명시합니다. [공식 모델 카드][S1]를 근거로 합니다. EXP21은 teacher 없이 새 가중치·새
Adam 상태에서 next-token cross entropy로 100B를 학습하도록 구성했습니다.
모델 크기가 비슷하더라도 초기화와 학습 경로가 같지는 않습니다.

Llama 3.2 3B의 어휘는 128,256이며 모델 카드는 8개 언어를 공식 지원합니다.
공식 지원 목록보다 넓은 언어 범위에서 학습했다는 설명도 함께 명시합니다. [S1], [S2]
EXP21은 128,128 어휘의 별도 NFC byte-level BPE를 사용하며 한국어를 포함한 15개 언어와
코드 지원을 목표로 합니다. **공식 지원 언어 수와 프로젝트 목표 수는 평가 수준이 다릅니다.**
Tokenizer 파일 계약은 [tokenizer README](../tokenizer/README.md)를 따릅니다.

32K와 다국어 성능은 EXP21 학습 후 검증할 목표이며 Llama보다 우수하다는 결과가 아닙니다.
현재 77B/4B/6B/13B 배분은 [EXP21 안내](../training/EXP21_PRETRAINING.md)에 기록합니다.

## 출처와 재생성

- [S1: Meta Llama 3.2 모델 카드][S1]: 원본 모델의 context·Tied·공식 언어·pruning/distillation 설명
- [S2: Meta-PyTorch Llama 3.2 builder][S2]: 3B의 depth·width·head·FFN·어휘·theta·context 설정
- [S3: Llama 3.2 구성 요소][S3]: Pre-RMSNorm·attention 구성·Tied readout 연결
- [S4: MultiHeadAttention][S4]: Global causal attention과 별도 learnable sink가 없는 계산 경로
- [S5: TiedLinear 공개 구현][S5]: `F.linear`를 사용하는 출력 계산
- [S6: Llama3ScaledRoPE][S6]: 주파수에 따른 Scaling
- [S7: FeedForward][S7]: SiLU gate·up·down 계산

프로젝트 쪽 근거는 [`decoder.py`](decoder.py), [`sink_lse.py`](sink_lse.py),
[`position.py`](position.py), [`hparam_search/model.py`](../hparam_search/model.py),
[`hparam_search/mup_utils.py`](../hparam_search/mup_utils.py)와 EXP21 설정입니다.
출처 링크는 공개 구현의 현재 branch를 가리키며 확인 날짜는 위에 기록합니다.

Matplotlib과 한글 글꼴이 있는 문서 환경에서 다음과 같이 재생성합니다. Torch나 학습
데이터를 로드하지 않습니다. Llama 쪽 문구는 위 날짜의 공식 자료를 기준으로 작성했으며,
비교 모델이 바뀌면 문구·출처·renderer를 함께 갱신합니다.

```bash
python model/render_llama_comparison.py --font /path/to/NotoSansKR-Regular.ttf
```

[S1]: https://github.com/meta-llama/llama-models/blob/main/models/llama3_2/MODEL_CARD.md
[S2]: https://github.com/meta-pytorch/torchtune/blob/main/torchtune/models/llama3_2/_model_builders.py
[S3]: https://github.com/meta-pytorch/torchtune/blob/main/torchtune/models/llama3_2/_component_builders.py
[S4]: https://github.com/meta-pytorch/torchtune/blob/main/torchtune/modules/attention.py
[S5]: https://meta-pytorch.org/torchtune/0.5/_modules/torchtune/modules/tied_linear.html
[S6]: https://github.com/meta-pytorch/torchtune/blob/main/torchtune/models/llama3_1/_position_embeddings.py
[S7]: https://github.com/meta-pytorch/torchtune/blob/main/torchtune/modules/feed_forward.py
