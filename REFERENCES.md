# 참고 문헌과 구현 근거

모델 설계와 학습 알고리즘에 참고한 논문 및 구현을 정리합니다.

## μP와 optimizer

| ID | 문헌·공식 구현 | 프로젝트에서 사용하는 범위 |
|---|---|---|
| M1 | Greg Yang et al. (2022 preprint). [Tensor Programs V: Tuning Large Neural Networks via Zero-Shot Hyperparameter Transfer](https://arxiv.org/abs/2203.03466v2). Algorithm 1, §6–7, Appendix B·D.1·F.4·G.2.1 | Proxy의 폭 방향 하이퍼파라미터 전이와 coordinate check의 근거입니다. 본 1M batch·100B schedule 전체에 대한 보장으로 사용하지 않습니다. |
| M2 | Microsoft. [mup](https://github.com/microsoft/mup), [readout source](https://github.com/microsoft/mup/blob/main/mup/layer.py), [optimizer source](https://github.com/microsoft/mup/blob/main/mup/optim.py) | 실행 버전은 `mup==1.0.0`입니다. Base shapes·infshape·초기화 도구를 사용하며 `MuSharedReadout`·`MuAdamW`를 그대로 호출하는 레시피와는 구분합니다. |
| M3 | EleutherAI. [GPT-NeoX tied logits](https://github.com/EleutherAI/gpt-neox/blob/main/megatron/model/gpt2_model.py), [nanoGPT-mup](https://github.com/EleutherAI/nanoGPT-mup), [model source](https://github.com/EleutherAI/nanoGPT-mup/blob/master/model.py). 후자는 Dey, Anthony, Hestness (2024)의 실무 안내와 연결됩니다. | 입력 embedding을 유지하고 출력에 `alpha_out / width_mult`를 적용하는 구현 사례입니다. 최초 제안에 대한 주장은 하지 않습니다. |
| M4 | Nolan Dey, Shane Bergsma, Joel Hestness (NeurIPS 2024), Table 1. [Sparse maximal update parameterization: A holistic approach to sparse training dynamics](https://papers.neurips.cc/paper_files/paper/2024/file/3b6aaffec941f98930753fa6d6de7263-Paper-Conference.pdf) | Tied unembedding의 width scaling을 비교하는 자료입니다. 본 모델은 dense이며 sparsity 방법론은 사용하지 않습니다. |
| O1 | Ilya Loshchilov, Frank Hutter (2017 preprint; ICLR 2019). [Decoupled Weight Decay Regularization](https://arxiv.org/abs/1711.05101) | AdamW의 근거입니다. 실제 감쇠량은 그룹별 `lr × weight_decay`에 의존합니다. |
| O2 | The OLMo Team (2025). [2 OLMo 2 Furious, §3.4.2](https://arxiv.org/html/2501.00656v3#S3.SS4.SSS2). Bakouch et al. (2025-07-08). [SmolLM3 기술 보고](https://huggingface.co/blog/smollm3) | Embedding decay 제외의 경험적 참고입니다. μP 필수 조건이나 tied decay를 절반으로 줄이는 규칙은 아닙니다. |

현재 프로젝트의 출력 scaling·그룹별 LR·decay 정책은 [tied 계약](hparam_search/TIED_READOUT.md),
탐색 도구는 [μP 가이드](hparam_search/README.md)를 참고하세요.

## Attention sink와 kernel

| ID | 문헌·공식 구현 | 프로젝트에서 사용하는 범위 |
|---|---|---|
| A1 | Zizhuo Fu, Wenxuan Zeng, Runsheng Wang, Meng Li (2026). [Attention Sink Forges Native MoE in Attention Layers: Sink-Aware Training to Address Head Collapse](https://arxiv.org/abs/2602.01203v3), §3.1·4.2, Appendix B.3 | Zero-value sink를 일반 attention 출력과 `sigmoid(LSE_real − sink)`로 분해하는 직접 근거입니다. 논문의 head load-balancing auxiliary loss는 사용하지 않습니다. |
| A2 | OpenAI (2025). [gpt-oss Torch reference](https://github.com/openai/gpt-oss/blob/main/gpt_oss/torch/model.py) | Query-head별 learnable sink를 softmax 정규화에 넣는 공개 구현 사례입니다. 본 local/global 비율·window·μP·kernel은 별도 설계입니다. |
| A3 | Evan Miller (2023-07-24). [Attention Is Off By One](https://www.evanmiller.org/attention-is-off-by-one.html) | 논문이 아닌 저자 기술 글입니다. 고정 zero-logit 항을 추가하는 개념적 배경이며 본 learnable sink와 구분합니다. |
| A4 | Joy Dong et al. (2025). [FlexAttention Part II — Trainable Biases](https://pytorch.org/blog/flexattention-for-inference/#trainable-biases). [PyTorch 2.10 API](https://docs.pytorch.org/docs/2.10/nn.attention.flex_attention.html), [backward source](https://github.com/pytorch/pytorch/blob/v2.10.0/torch/_higher_order_ops/flex_attention.py) | Broadcast bias의 atomic gradient 누적은 병목 가설의 근거입니다. LSE 역전파는 사용하는 PyTorch 빌드에서 직접 검증하세요. |
| A5 | Tri Dao (2023). [FlashAttention-2](https://arxiv.org/abs/2307.08691). Dao-AILab. [CuTe sink backward source](https://github.com/Dao-AILab/flash-attention/blob/main/flash_attn/cute/flash_bwd_postprocess.py) | 효율적 attention의 배경 및 해석적 sink reduction의 대안으로 조사했습니다. EXP20 backend는 **FlexAttention + LSE gate**이며 이 패키지나 custom reduction은 사용하지 않습니다. |

FP32 gate·softplus 표현·LSE gradient 보존·수치 검증 방법은
[프로젝트 sink 최적화 기록](model/SINK_GRADIENT_OPTIMIZATION.md)에 구분합니다.

## 모델과 context 확장

| ID | 문헌 | 프로젝트에서 사용하는 범위 |
|---|---|---|
| C1 | Joshua Ainslie et al. (EMNLP 2023). [GQA: Training Generalized Multi-Query Transformer Models from Multi-Head Checkpoints](https://arxiv.org/abs/2305.13245) | Q 24/KV 8의 grouped-query 구조를 참고합니다. Checkpoint uptraining 절차는 사용하지 않습니다. |
| C2 | Biao Zhang, Rico Sennrich (NeurIPS 2019). [Root Mean Square Layer Normalization](https://arxiv.org/abs/1910.07467). Noam Shazeer (2020). [GLU Variants Improve Transformer](https://arxiv.org/abs/2002.05202) | 각각 RMSNorm과 SwiGLU의 근거입니다. |
| C3 | Jianlin Su et al. (2021). [RoFormer](https://arxiv.org/abs/2104.09864). Shouyuan Chen, Sherman Wong, Liangjian Chen, Yuandong Tian (2023). [Extending Context Window of Large Language Models via Positional Interpolation](https://arxiv.org/abs/2306.15595v2) | RoPE 및 위치를 factor로 나누는 PI의 근거입니다. Theta 10,000, factor 1/2/4/8, 단계 예산·75/25 혼합·LR는 프로젝트 선택입니다. |
| C4 | Jordan Hoffmann et al. (2022). [Training Compute-Optimal Large Language Models](https://arxiv.org/abs/2203.15556). Meta Llama Team (2024). [The Llama 3 Herd of Models](https://arxiv.org/abs/2407.21783) | 예산과 학습 절차의 비교 자료입니다. 100B는 B200 실측·가용 기간에 따른 결정이며 compute-optimal 또는 타 모델과 동등한 품질을 주장하지 않습니다. |
| C5 | Bowen Peng, Jeffrey Quesnelle, Honglu Fan, Enrico Shippole. [YaRN](https://arxiv.org/abs/2309.00071v3), §3.2–3.3. [저자 구현](https://github.com/jquesnelle/yarn), [Transformers YaRN 계산](https://github.com/huggingface/transformers/blob/main/src/transformers/modeling_rope_utils.py). 확인일 2026-10-23. | EXP21 checkpoint의 [YaRN 전환 경로](training/YARN_CONTINUATION.md)에 대역별 주파수 보간과 attention magnitude를 적용합니다. 4K는 그대로 유지합니다. Sink logit을 temperature로 곱하지 않는 결합 정책은 프로젝트 선택이며 별도 수치 검사로 확인합니다. |

## Tokenizer·평가·관측

| ID | 공식 출처 | 프로젝트에서 사용하는 범위 |
|---|---|---|
| T1 | Rico Sennrich, Barry Haddow, Alexandra Birch (ACL 2016). [Neural Machine Translation of Rare Words with Subword Units](https://aclanthology.org/P16-1162/). [HF Tokenizers ByteLevel](https://huggingface.co/docs/tokenizers/api/pre-tokenizers#tokenizers.pre_tokenizers.ByteLevel) | BPE subword의 배경과 byte-level 구현의 참고입니다. 128,128 vocabulary·언어 비율·평가 임계값은 프로젝트 선택입니다. |
| T2 | Unicode Consortium. [UAX #15](https://www.unicode.org/reports/tr15/), [UAX #29](https://www.unicode.org/reports/tr29/) | 각각 NFC와 grapheme segmentation 기준입니다. Token 경계가 모든 grapheme 경계와 일치해야 한다는 규칙은 아닙니다. |
| E1 | Cheng-Ping Hsieh et al. (2024). [RULER: What's the Real Context Size of Your Long-Context Language Models?](https://arxiv.org/abs/2404.06654), [공식 구현](https://github.com/NVIDIA/RULER) | 학습 후 장문맥 품질 평가의 참고입니다. 현재 RULER 점수나 자체 benchmark 구현 완료를 주장하지 않습니다. |
| S1 | Aim maintainers. [Aim v3.29.1](https://github.com/aimhubio/aim/tree/v3.29.1) | SDK 출처입니다. 프로젝트의 별도 JSONL observer·재개·rollback·오류 격리는 [Aim 안내](training/AIM_TRACKING.md)에 기록합니다. |
