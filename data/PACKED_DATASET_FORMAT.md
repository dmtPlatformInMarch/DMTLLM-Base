# DMT Packed Dataset Format v1

학습 리더가 사용하는 형식은 **`dmt-token-stream` version 1**입니다. [패킹 도구](../training/CUSTOM_DATA.md)로 새 데이터를 만들 수 있습니다. 아래 경로와 그룹은 기본 레시피의 예시입니다.

## 1. 디렉터리 구성

아래는 학습 reader가 참조하는 항목입니다.

```text
data/corpora/packed/v1/
├── manifest.json
├── train/
│   ├── <group>/
│   │   ├── shard-000000.bin
│   │   ├── shard-000000.idx
│   │   ├── shard-000001.bin
│   │   ├── shard-000001.idx
│   │   └── ...
│   └── ...
└── validation/
    ├── <group>/
    │   ├── shard-000000.bin
    │   ├── shard-000000.idx
    │   └── ...
    └── ...
```

자연어·교육 영어는 `en`, `en-edu`, `ko`, `zh`, `ja`, `es`, `ar`, `fr`, `pt`,
`de`, `hi`, `ru`, `it`, `id`, `vi`, `th`의 **16개 group**입니다.
코드·문서·설정은 **22개**, 보충 데이터는 **8개 `supp-*` group**입니다.
전체 46개 이름은 [설계 파일](../training/pretraining_exp21_100b_32k_plan.json)의 `data.groups`에 있습니다.

## 2. Tokenizer 계약

| 항목 | 값 |
|---|---|
| Artifact | `tokenizer/artifacts/bpe_128k_weighted_15lang_code/tokenizer.json` |
| SHA-256 | `d3c4484862884d96e886d1b2805261df349e5934f0605118f7f126f2bf3736de` |
| Vocabulary | **128,128** |
| `<|pad|>` / `<|unk|>` | **0 / 1** |
| `<|begin_of_text|>` / `<|end_of_text|>` | **2 / 3** |

데이터셋의 token ID와 모델의 tokenizer는 같은 vocabulary와 special-token ID를 사용합니다.

## 3. Token shard

`shard-NNNNNN.bin`은 header와 압축이 없는 **little-endian `uint32`** token 배열입니다.
파일 크기는 `tokens × 4` bytes입니다. Shard마다 token 수가 다르므로
manifest의 실측값을 사용합니다. 공개 패커는 기본적으로 1억 토큰을 기준으로 샤드를 나누며 긴 문서는 분할하지 않습니다.

문서는 하나의 shard 안에서 연속된 token 범위를 차지하고 마지막에 공식 토크나이저 기준 EOT ID **3**이
있습니다. 별도의 padding·고정 길이 sample·loss-mask 파일은 없습니다.
모든 ID는 `0 <= id < vocab_size`를 만족합니다. 사용자 토크나이저의 어휘 크기와 EOT ID는 manifest를 따릅니다.

## 4. Document index

각 `.bin`에는 같은 stem의 `.idx`가 있습니다. `.idx`는 header 없는
**16-byte little-endian `<QII` record** 배열입니다.

| Byte offset | Type | 필드 | 의미 |
|---:|---|---|---|
| 0 | `uint64` | `token_offset` | 문서 시작 위치, byte가 아닌 token 단위 |
| 8 | `uint32` | `token_length` | 마지막 EOT를 포함한 문서 길이 |
| 12 | `uint32` | `flags` | v1은 0 |

첫 offset은 0이며 record는 token 배열을 순서대로 빈틈없이 덮습니다. 문서는 서로
겹치지 않고 마지막 record의 끝은 shard token 수와 같습니다. 길이는 1 이상이며,
index 크기는 `documents × 16` bytes입니다.

## 5. Manifest

루트 `manifest.json`을 학습 입력의 기준으로 사용합니다. Shard 경로는 dataset root에
대한 상대 경로이며, 절대 경로나 root 바깥을 참조하는 경로는 허용하지 않습니다.

| 필드 | 값 또는 구조 |
|---|---|
| `format` / `version` | `dmt-token-stream` / `1` |
| `completed` | `true` |
| `dtype` / `byte_order` | `uint32` / `little` |
| `tokenizer` | `path`, `sha256`, `vocab_size`, `end_of_text_id` |
| `splits.train` / `splits.validation` | `tokens`, `documents`, `groups` |
| `splits.<split>.groups.<group>` | `tokens`, `documents`, `shards` |
| 각 `shards[]` | `index`, `bin`, `idx`, `tokens`, `documents`, `bin_bytes`, `idx_bytes`, `bin_sha256`, `idx_sha256` |

예를 들어 `train.en` group의 첫 shard 경로는 `train/en/shard-000000.bin`과
`train/en/shard-000000.idx`입니다. Group별 shard 합계와 split 합계는 일치합니다.
학습 reader에 필요한 필드만 위에 명시합니다.

## 6. 학습 sample과 collator

Sequence length가 `S`이면 sample은 연속된 **`S+1` tokens**입니다. Input은 앞의
`S`개, label은 뒤의 `S`개이며 label 전체에 causal-LM loss를 적용합니다.
문서 경계를 넘는 sample은 EOT로 경계를 표시하며 shard 경계는 넘지 않습니다.
`S+1`개보다 짧은 shard tail은 해당 sample 공간에서 제외합니다.

4K stream sample과 문서 내부 8K/16K/32K sample은 같은 `.bin`·`.idx`를 사용합니다.
Group 선택과 학습 노출 예산은 학습 계획을 따르고, 별도 mixture 지정이 없으면
실제 train token 수에 비례합니다. Shard 개수나 파일 압축률을 weight로 사용하지 않습니다.
[리더와 collator 구현](../training/data.py) · [고정 순서 생성](../training/ordered_data.py)
