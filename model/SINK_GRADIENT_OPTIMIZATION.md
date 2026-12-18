# Flex-LSE와 학습 가능한 zero-value sink

한 query·head에서 허용된 실제 key의 score를 `z_j`, sink logit을 `s`라고 하면 현재
출력은 다음과 같습니다. `z_j`에는 현재 QK scale과 causal/local mask가 반영됩니다.

```text
Z      = sum_j exp(z_j)
normal = sum_j exp(z_j) * v_j / Z
sink_output = sum_j exp(z_j) * v_j / (Z + exp(s))
            = normal * sigmoid(log(Z) - s)
```

[sink_lse.py](sink_lse.py)는 실제 토큰에 대해 FlexAttention 출력과 log-sum-exp를 구하고, 출력 투영 전에 FP32로 gate를 적용합니다. 각 쿼리 헤드의 sink logit은 학습 가능하며 가상 KV를 저장하지 않습니다. Q와 K가 gate에도 영향을 주므로 LSE를 역전파 그래프에서 분리하지 않습니다.

## 수치 검증

저장소 루트에서 다음 명령으로 독립적인 dense 계산과 출력 및 그래디언트를 비교합니다. CUDA 테스트에는 지원되는 GPU와 PyTorch가 필요합니다.

```bash
PYTHONPATH=tests python -m unittest -v test_training_sink_lse test_training_model
```

[모델 구조](ARCHITECTURE.md) · [YaRN의 sink 처리](../training/YARN_CONTINUATION.md) · [논문과 구현 근거](../REFERENCES.md)
