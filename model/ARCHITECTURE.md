# EXP21 모델 구조도

![최종 YaRN 구조](../monitoring/static/model-architecture.svg)

최종 모델은 4K RoPE 이후 8K부터 [YaRN](../training/YARN_CONTINUATION.md)으로
주파수 대역별 보간과 Q·K magnitude를 적용했습니다.

## 초기 Linear PI 설계

![EXP21 모델 구조: 전체 모델, Decoder block, GQA와 zero-value sink](architecture_exp21.png)

리포트에 첨부할 때는 [PNG](architecture_exp21.png)를 사용합니다.
확대하거나 편집할 때는 [SVG](architecture_exp21.svg)를 사용합니다.
모델 설정은 [`pretraining_exp21_100b_32k_plan.json`](../training/pretraining_exp21_100b_32k_plan.json)을 따릅니다.
설명은 한글로 표기하며 Local/Global decoder block·Tied·Scaling·zero-value와
sink·GQA·RoPE·RMSNorm·SwiGLU·LSE 같은 기술 키워드 및 수식은 그대로 유지합니다.

## 전체 모델

```mermaid
flowchart TD
    I["입력 토큰 ID · [B, T]"] --> E["토큰 임베딩 W_E<br/>128,128 × 3,072"]
    E --> L1
    subgraph Cycle["4개 블록을 7회 반복 · 총 28층"]
        direction TB
        L1["Local decoder block<br/>최근 2,048토큰 · 미래 참조 차단"]
        L2["Local decoder block<br/>최근 2,048토큰 · 미래 참조 차단"]
        L3["Local decoder block<br/>최근 2,048토큰 · 미래 참조 차단"]
        G["Global decoder block<br/>현재 위치까지의 전체 문맥"]
        L1 --> L2 --> L3 --> G
    end
    G --> N["최종 RMSNorm"]
    N --> S["출력 경로에만 Scaling<br/>α = 0.05 / 8 = 0.00625"]
    S --> H["Tied readout<br/>logits = (α · h) W_Eᵀ"]
    E -. "Tied weights · W_E" .-> H
    H --> O["어휘별 로짓 · [B, T, 128,128]"]
    O --> CE["학습 시: 다음 토큰 예측 교차 엔트로피"]
    classDef local fill:#eef4ff,stroke:#2362c5,color:#14243c;
    classDef global fill:#e9f7f4,stroke:#087d78,color:#14243c;
    classDef tied fill:#f5f0fb,stroke:#7550a8,color:#14243c;
    class L1,L2,L3 local;
    class G global;
    class E,S,H tied;
```

Local 층 21개와 Global 층 7개로 구성합니다. Local 마스크는 현재 위치를 포함한
최근 2,048토큰을 허용하고, Global 마스크는 현재 위치까지 모든 토큰을 허용합니다.

입력 임베딩과 readout은 Tied 구성으로 같은 `nn.Parameter`를 사용합니다. 입력 임베딩에
별도 `sqrt(d)` Scaling을 적용하지 않으며 `input_mult=1`을 사용합니다. Readout 직전에만
`output_mult / width_mult` Scaling을 적용합니다. `width_mult`는 `3,072 / 384 = 8`입니다.
Tied 가중치는 파라미터 수에서 한 번만 계산합니다.

## Decoder block 내부

```mermaid
flowchart TD
    X["입력 x · 은닉 차원 3,072"] --> N1["RMSNorm"]
    N1 --> A["GQA 어텐션 + 학습 가능한 sink<br/>Q 24 / KV 8헤드 · 헤드 차원 128"]
    A --> R1(("+"))
    X --> R1
    R1 --> N2["RMSNorm"]
    N2 --> F["SwiGLU FFN<br/>3,072 → 8,192 → 3,072"]
    F --> R2(("+"))
    R1 --> R2
    R2 --> Y["블록 출력 · 은닉 차원 3,072"]
```

각 하위 연산 앞에서 RMSNorm을 적용하고 어텐션과 FFN 뒤에 잔차를 더합니다.
FFN은 `down_proj(SiLU(gate_proj(x)) * up_proj(x))`를 계산합니다.
선형 변환은 편향을 사용하지 않으며 dropout은 0입니다.

## GQA와 sink

```mermaid
flowchart TD
    X["정규화된 은닉 상태"] --> Q["Q 선형 변환 · 24 × 128"]
    X --> K["K 선형 변환 · 8 × 128"]
    X --> V["V 선형 변환 · 8 × 128"]
    Q --> QR["RoPE + 위치 보간 (PI)"]
    K --> KR["RoPE + 위치 보간 (PI)"]
    QR --> A["FlexAttention + GQA<br/>미래 참조 차단 · Local 또는 Global 문맥"]
    KR --> A
    V --> A
    A --> OUT["일반 어텐션 출력 A"]
    A --> LSE["실제 key들의 LSE"]
    S["학습 가능한 sink 로짓 s<br/>Query 헤드마다 1개"] --> GATE["g = exp(-softplus(s - LSE))"]
    LSE --> GATE
    OUT --> MUL["zero-value sink 게이트<br/>A ⊙ g · 헤드별 적용"]
    GATE --> MUL
    MUL --> O["헤드 병합 + 출력 선형 변환<br/>3,072 → 3,072"]
```

RoPE는 Q와 K에만 적용합니다. GQA는 세 query 헤드가 하나의 K/V 헤드를 공유합니다.
sink는 입력 토큰이나 물리적인 K/V 항목을 추가하지 않습니다. 학습 가능한 sink 로짓은
층마다 24개, 전체 `28 × 24 = 672`개입니다.

`flex-lse` 구현은 실제 key의 어텐션 출력과 LSE를 구하고,
`exp(-softplus(s - LSE)) = sigmoid(LSE - s)`의 zero-value sink 게이트를 헤드 출력에 곱합니다.
게이트·곱셈은 FP32에서 계산하고 결과를 원래 자료형으로 돌립니다. LSE 기울기를 유지하며
게이트 적용은 헤드 병합과 출력 선형 변환보다 먼저 수행합니다.

EXP21의 4K→8K→16K→32K 단계는 각각 77B·4B·6B·13B입니다. RoPE theta는 10,000,
PI Scaling은 1/2/4/8이며 Local 범위는 모든 단계에서 2,048을 유지합니다.
블록 활성화 재계산은 4K·8K·16K에서 끄고 32K에서 켜지만 순전파 구조는 같습니다.

## 그림 재생성

`render_architecture.py`는 계획 파일의 크기·헤드 수·파라미터 수·학습 예산을 읽어 PNG와 SVG를
생성합니다. Matplotlib과 한글 글꼴이 설치된 별도 문서 환경에서 프로젝트 루트 기준으로 실행합니다.
Torch나 학습 데이터를 로드하지 않으며 학습 환경에 설치할 필요가 없습니다.

```bash
python model/render_architecture.py
# 시스템에 한글 글꼴이 없으면 파일 경로를 지정합니다.
python model/render_architecture.py --font /path/to/NotoSansKR-Regular.ttf
```

시스템의 Noto Sans KR·Noto Sans CJK KR·나눔고딕 등을 자동으로 찾습니다. SVG에는 글자
윤곽을 포함하므로 보는 환경에 같은 글꼴이 없어도 한글이 유지됩니다. 원문 문구를
수정하려면 이 문서의 Mermaid나 Python renderer를 사용합니다.

이 renderer는 현재 `[Local, Local, Local, Global]` 반복·tied output-scaled readout·dropout 0·
`flex-lse` 구성을 대상으로 합니다. 해당 구조가 바뀌면 그림과 renderer를 함께 수정합니다.

구현 근거는 [`decoder.py`](decoder.py), [`hparam_search/model.py`](../hparam_search/model.py),
[`sink_lse.py`](sink_lse.py), [`position.py`](position.py)에서 확인합니다.
연구·수식의 인용과 검증 방법은 [model README](README.md)와
[sink 최적화 기록](SINK_GRADIENT_OPTIMIZATION.md)에 연결합니다.
