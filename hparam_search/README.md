# μP 모델 구성과 하이퍼파라미터 탐색

[폭 설정](../configs/exp11_mup_width_3072.json)은 레이어 수와 head dimension을 고정하고 모델 폭을 바꿉니다. 기준 폭은 384, delta 폭은 768, 목표 폭은 3,072입니다. [가중치 공유와 출력 스케일](TIED_READOUT.md)은 입력 임베딩과 출력층에 같은 파라미터를 쓰는 방법을 설명합니다.

## 구조 확인

[실행 환경](../scripts/README.md)을 준비한 뒤 저장소 루트에서 실행합니다.

```bash
CFG=configs/exp11_mup_width_3072.json
python -m hparam_search --config "$CFG" describe
python -m hparam_search doctor --require-cuda
python -m hparam_search --config "$CFG" make-base-shapes --help
python -m hparam_search --config "$CFG" coord-check --help
python -m hparam_search --config "$CFG" search --help
```

기본 모델에는 [base shapes](artifacts/base_384_delta_768.bsh)가 포함되어 있습니다. 모델 구성을 변경하면 새 경로에 base shapes를 생성하고 학습 설정의 `base_shapes`를 갱신하세요. 사용자 데이터용 설정 생성기는 어휘 크기가 바뀌는 경우 이 과정을 처리합니다.

## 검증 순서

1. [config.py](config.py)에서 폭과 head 수의 제약을 확인합니다.
2. `coord-check`로 폭에 따른 활성값과 출력 스케일을 비교합니다.
3. `search`에서 동일한 토큰 예산과 검증셋으로 학습률 및 출력 배율을 비교합니다.
4. 목표 폭에서 손실과 메모리 사용량을 다시 확인합니다. [학습 가이드](../training/README.md)에서 전체 실행 절차를 확인할 수 있습니다.

[μP 구현](mup_utils.py) · [옵티마이저 정책](optimizer_policy.py) · [참고 문헌](../REFERENCES.md)
