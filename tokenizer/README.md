# 학습용 Tokenizer

DMTLLM Base는 아래의 동결된 tokenizer artifact를 사용합니다.
최종 vocabulary는 **128,128**, normalization은 **NFC**, 모델은 byte-level BPE입니다.

가중치와 tokenizer가 포함된 Hub 커밋을 검토한 뒤 전체 SHA를 `DMT_REVISION`에 설정합니다.
저장소 루트에서 다음 명령으로 학습용 BPE를 받습니다.

```bash
dest=tokenizer/artifacts/bpe_128k_weighted_15lang_code
hf download DMTLabs-AI/DMTLLM tokenizer.json --revision "${DMT_REVISION:?set a reviewed commit SHA}" --local-dir "$dest"
echo "d3c4484862884d96e886d1b2805261df349e5934f0605118f7f126f2bf3736de  $dest/tokenizer.json" | sha256sum -c -
```

| 항목 | 값 |
|---|---|
| `tokenizer.json` SHA-256 | `d3c4484862884d96e886d1b2805261df349e5934f0605118f7f126f2bf3736de` |
| Vocabulary | **128,128** |
| `<|pad|>` | **0** |
| `<|unk|>` | **1** |
| `<|begin_of_text|>` | **2** |
| `<|end_of_text|>` | **3** |

지원 언어는 영어·한국어·중국어·일본어·스페인어·아랍어·프랑스어·포르투갈어·독일어·
힌디어·러시아어·이탈리아어·인도네시아어·베트남어·태국어이며 코드 token도 공유합니다.
학습 데이터셋의 ID 배열은 이 artifact와 같은 vocabulary·special-token ID를 사용합니다.
파일을 교체해 기존 데이터셋이나 checkpoint에 암묵적으로 적용하지 않습니다.

최종 데이터 파일 구조는 [Packed Dataset Format v1](../data/PACKED_DATASET_FORMAT.md),
현재 모델·optimizer·학습 설정은 [EXP21 안내](../training/EXP21_PRETRAINING.md),
BPE·Unicode의 방법론 참고 문헌은 [REFERENCES.md](../REFERENCES.md)에 정리합니다.
