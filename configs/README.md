# 학습 설정 선택

자체 데이터를 사용할 때는 [패킹 및 설정 생성 가이드](../training/CUSTOM_DATA.md)에 따라 새 설정을 생성합니다. 아래 파일은 공개 모델의 구조와 학습 조건을 확인하거나 동일한 형식의 실험을 구성할 때 참고하세요.

| 목적 | 설정 | 확인할 내용 |
|---|---|---|
| 모델 구조 | [폭과 레이어 구성](exp11_mup_width_3072.json) | vocabulary, GQA, local/global 패턴, μP 기준 폭 |
| 학습 순서 준비 | [prepare](exp21_pretraining_100b.json) | 패킹 데이터 경로, 설계 파일, 검증 구간 |
| 옵티마이저와 정밀도 | [reference](exp21_pretraining_100b_reference.json) | 학습률, BF16, Flex-LSE, loss chunk |
| 최종 사전학습 | [YaRN](exp21_pretraining_100b_yarn.json) | 문맥 확장 방식, 로그와 저장 주기 |
| 단계별 예산 | [설계 JSON](../training/pretraining_exp21_100b_32k_plan.json) | 단계별 업데이트 수와 그룹별 할당량 |

```bash
python -m training.yarn_main --config configs/exp21_pretraining_100b_yarn.json describe
```

설계 JSON에는 기본 위치 보간 설정이 들어 있습니다. 실제 학습에 적용되는 YaRN 계수는 [yarn_config.py](../training/yarn_config.py)가 계산하며 위 명령으로 확인할 수 있습니다. 데이터별 수량과 해시는 고정 순서 검증에 사용합니다. 원본 학습 데이터는 배포하지 않습니다.

## 선택적 도구

번호는 설정과 실행기를 연결하는 식별자입니다. 번호순으로 실행할 필요는 없습니다.

- `exp01`–`exp11`은 [μP 구조와 탐색](../hparam_search/README.md)에 사용합니다.
- `exp12`–`exp15`는 단일 문맥 학습 설정입니다. `exp15`는 학습 순서 생성 시 사용하는 배치 규격도 정의합니다.
- `exp16`과 `exp20`은 Linear PI 실행기의 기본 설정입니다. `exp17`–`exp19`는 배치와 학습률 탐색에 사용합니다.
- `exp21`의 실행 명령과 단계별 배치 구성은 [학습 가이드](../training/README.md)에 있습니다.
