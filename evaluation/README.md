# Base 모델 평가

최종 step 95,367의 네이티브 BF16 어댑터와 lm-eval 0.4.12를 사용한 전체 split 결과입니다.
데이터셋별 원본 revision은 기록에서 확인되지 않아 재실행 시 다운로드한 버전을 함께 기록해야 합니다.

| Benchmark | Metric | Shots | Questions | Score (%) |
|---|---|---:|---:|---:|
| HellaSwag | `acc_norm` | 0 | 10,042 | 44.66 |
| PIQA | `acc` | 0 | 1,838 | 68.34 |
| ARC-Easy | `acc` | 0 | 2,376 | 53.07 |
| MMLU | `acc` | 5 | 14,042 | 24.47 |

고정 4K 검증셋 CE는 step 73,432에서 2.4663, step 95,367에서 2.4627입니다.
최종 32K 문서 내부 검증 CE는 2.3343이며 각 평가는 1,048,576 targets입니다.
32K RULER는 2/13개 과제, HumanEval과 MBPP는 생성 단계까지 완료했습니다.

## Transformers로 실행

검토한 로컬 배포본을 사용합니다. Hub에서는 경로를 `DMTLabs-AI/DMTLLM`으로 교체하고
`--revision "$DMT_REVISION"`으로 가중치를 포함한 40자리 커밋 SHA를 지정합니다.
`--trust-remote-code`는 모델 Python 실행에 동의할 때만 사용합니다. 보고서에 해당 옵션과 리비전을 기록합니다.

```bash
python -m pip install torch==2.10.0 -r evaluation/requirements-hf.txt
python -m evaluation --hf-model hf_export/outputs/DMTLLM --trust-remote-code \
  --tasks hellaswag piqa arc_easy mmlu --precision bf16 --output evaluation/results/hf.json
```

네이티브 기준선은 직접 학습한 stage export와 학습 환경에서 재실행합니다.

```bash
python -m pip install -r evaluation/requirements.txt
python -m evaluation --tasks hellaswag piqa arc_easy mmlu --precision bf16 --output evaluation/results/native.json
```

## Base 모델 벤치마크

기존 DMTLLM 환경에서 프로젝트 루트를 기준으로 실행합니다. 첫 실행 시 각 데이터셋을
Hugging Face에서 다운로드합니다. `--tasks`를 생략하면 한국어 Belebele 5-shot이 실행됩니다.

```bash
uv pip install -r evaluation/requirements.txt
# 0·5·8-shot을 함께 시험 실행
uv run python -m evaluation --tasks piqa belebele gsm8k --limit 1 \
  --output evaluation/results/smoke.json

# 전체 15개 과제, 지원 언어 전체, RULER 네 길이
uv run python -m evaluation --tasks all --languages all --lengths 4096 8192 16384 32768 \
  --device cuda --output evaluation/results/dmtllm/report.json \
  --output-dir evaluation/results/dmtllm/coding
```

| 기본 shot | 태스크 |
|---|---|
| 0 | `hellaswag`, `piqa`, `arc_easy`, `arc_challenge`, `winogrande`, `humaneval`, `mbpp`, `ruler` |
| 5 | `mmlu`, `kmmlu`, `haerae`, `belebele`, `global_mmlu` |
| 8 | `gsm8k`, `mgsm` |

`--tasks all`은 과제만 선택합니다. 언어를 생략하면 Belebele·Global-MMLU는 한국어,
MGSM은 영어로 실행하며 RULER는 기본 4096입니다. HumanEval·MBPP는 생성 파일만 저장합니다.
`--generate-only`는 코드 과제만 선택할 때 사용하세요.

| 태스크 | 평가 내용 | 결과 |
|---|---|---|
| `hellaswag` | 상황에 이어질 문장 | 정확도, 길이 정규화 정확도 |
| `piqa` | 물리적 상식 | 정확도, 길이 정규화 정확도 |
| `arc_easy`, `arc_challenge` | 과학 객관식 | 정확도, 길이 정규화 정확도 |
| `winogrande` | 빈칸에 들어갈 대상을 문맥으로 구분 | 정확도 |
| `mmlu`, `kmmlu` | 영어·한국어 과목별 지식 | lm-eval 과목 그룹 정확도 |
| `belebele` | 다국어 독해 | 언어별 정확도 및 단순 평균 |

여러 과제를 지정하면 모델을 한 번 로드하고 입력 순서대로 한 번씩 평가합니다.
`--num-fewshot`을 명시하면 모든 선택 과제에 같은 값이 적용됩니다. HumanEval·MBPP·RULER는
0-shot 고정이므로 이 과제들과 함께 실행할 때는 기본 설정을 권장합니다.
결과 JSON의 `num_fewshot_by_task`에 과제별 설정을 기록하고, 모든 값이 같을 때만
최상위 `num_fewshot`도 기록합니다. `--limit`은 과제별 상한이며 MMLU·KMMLU는
과목별, Belebele는 언어별로 적용합니다.
아래의 HF 설치 후 같은 명령에 `--hf-model Qwen/Qwen2.5-3B`를 추가하면
비교 모델을 평가할 수 있습니다. 모델마다 출력 파일명을 다르게 지정하세요.

JSON에서 `benchmarks`는 과제별 결과, `languages`와 `macro_accuracy`는 Belebele 결과입니다.
`accuracy`는 후보 전체의 조건부 로그확률 합으로 채점한 정답률입니다.
`accuracy_normalized`는 태스크가 제공하는 경우 후보 문자 수로 정규화한 `acc_norm`입니다.
`prediction_counts`와 `confusion_matrix`는 원점수 기준이며 행은 정답, 열은 예측입니다.
A, B, C, …는 보기 순서이며 ARC처럼 문항마다 보기 개수가 다르면 가장 긴 문항에 맞춥니다.
WinoGrande는 두 후보를 각각 넣은 문맥에서 공통 뒷부분의 로그확률을 비교합니다.

## 다국어 독해 평가 (Belebele)

프로젝트 루트에서 기존 DMTLLM 추론 환경에 평가 의존성을 추가합니다.
첫 실행에는 Hugging Face의 [facebook/belebele](https://huggingface.co/datasets/facebook/belebele)
다운로드가 필요합니다.

```bash
python -m pip install -r evaluation/requirements.txt
python -m evaluation.belebele --languages ko --limit 1
python -m evaluation.belebele --languages ko en ja zh --output /tmp/belebele-4.json
python -m evaluation.belebele --languages all --device cuda --output /tmp/belebele-15.json
uv run python -m evaluation.belebele --languages all --num-fewshot 0 --device cuda --output /tmp/belebele-15-0shot.json
```

기본 모델은 `training/runs/exp21_100b_32k_yarn/exports/extend32k`이며
`--export-dir`로 다른 YaRN export를 지정할 수 있습니다. 가변 입력 길이에 따른
재컴파일을 피하기 위해 reference attention을 사용합니다. 기본 정밀도는 CPU에서
FP32, CUDA에서 export 정밀도입니다. `--device cpu`로 CPU 실행을 지정할 수 있습니다.

공식 [lm-eval Belebele 태스크](https://github.com/EleutherAI/lm-evaluation-harness/tree/v0.4.12/lm_eval/tasks/belebele)의
템플릿으로 채팅 형식 없이 A/B/C/D 레이블의 조건부 로그확률을 비교합니다.
기본값은 5-shot이며 각 문항 앞에 해당 언어의 예시 5개를 넣습니다. 예시 없이 평가하려면
`--num-fewshot 0`을 지정하세요. 예시와 문항을 합친 입력이 모델의 문맥 길이 안에 들어야 합니다.
결과 JSON의 `num_fewshot`에 지정한 예시 개수를 기록합니다.
언어당 900문항이며
`--limit`은 언어별 문항 수를 제한하므로 시험 실행 결과는 전체 점수와 구분합니다.
지원 언어는 ko en zh(간체) ja ar(표준 아랍어) hi th ru vi es fr de pt id it입니다.
JSON에는 각 언어의 정확도(0~1), 문항 수, 태스크 ID와 버전, 언어별 정확도의
단순 평균(`macro_accuracy`) 및 실행 조건을 기록합니다. DMTLLM 결과에는
모델·토크나이저 해시와 학습 step도 포함됩니다.

### Hugging Face Base 모델 비교

기존 추론 환경에 HF 백엔드를 추가하고, 두 모델에 같은 언어와 예시 수를 지정합니다.
아래는 한국어 10문항을 사용하는 실행 확인 예시입니다.

```bash
uv pip install -r evaluation/requirements-hf.txt
uv run python -m evaluation.belebele --hf-model Qwen/Qwen2.5-3B \
  --languages ko --num-fewshot 5 --limit 10 --device cuda --precision bf16 \
  --output evaluation/results/qwen25_3b_ko_5shot.json
uv run python -m evaluation.belebele \
  --languages ko --num-fewshot 5 --limit 10 --device cuda --precision bf16 \
  --output evaluation/results/dmtllm_ko_5shot.json
```

전체 비교는 두 명령에서 `--limit 10`을 빼고 `--languages all`과 새 출력 파일명을 사용합니다.
`--hf-model`에는 Hub ID 또는 로컬 Transformers 모델 디렉터리를 지정합니다.
`--export-dir`와 동시에 사용할 수 없습니다. HF 모델은 lm-eval의 HFLM이 자체 토크나이저로
채점하며, `--precision auto`는 Transformers의 자동 dtype 선택을 따릅니다.
결과에는 `hf_model`, 확인 가능한 경우 Hub 커밋 해시(`hf_revision`), Transformers 버전이 담깁니다.

## 중단된 평가 재개

기존 명령에 `--resume`을 추가하고 같은 `--output`을 지정하세요. 이미 저장된 일반 과제,
언어별 결과, RULER의 길이별 하위 과제를 건너뜁니다. 중단된 하위 과제는 처음부터 다시
평가합니다. 코드 생성은 기존 JSONL과 메타데이터를 확인하므로 같은 `--output-dir`을 사용하세요.
모델 정보, 기기, 정밀도, 평가기 버전, 문항 제한과 선택한 과제의 shot 설정이 일치해야 합니다.
결과는 같은 폴더의 임시 파일에 쓴 후 교체합니다. 한 보고서에 여러 프로세스가 동시에 쓰지 마세요.

전체 평가 중 RULER에서 중단됐다면 아래처럼 RULER만 선택해도 나머지 결과가 보존됩니다.
기존 보고서에 저장된 길이와 언어가 있으면 해당 결과를 포함해 평균을 다시 계산합니다.

```bash
uv run --no-sync python -u -m evaluation --resume --tasks ruler \
  --lengths 4096 8192 16384 32768 --device cuda --precision bf16 \
  --output evaluation/results/dmtllm/report.json
```

HF 모델은 원래의 `--hf-model`과 해당 모델의 보고서 경로를 지정하세요. HotpotQA는
[lm-eval의 QA 구현](https://github.com/EleutherAI/lm-evaluation-harness/blob/main/lm_eval/tasks/ruler/qa_utils.py)에서
사용하는 Hugging Face 미러의 고정 리비전을 받아 SHA-256 검증 후 사용합니다.

## 코드 생성과 별도 채점

### GPU 서버에서 생성

[EvalPlus](https://github.com/evalplus/evalplus) 0.3.1의 HumanEval+ v0.1.10(164문항),
MBPP+ v0.2.0(378문항) 공식 파일을 사용합니다. MBPP 원본 전체 또는 3-shot 평가와
문항·프롬프트가 다릅니다. 두 과제 모두 Base 모델에 0-shot으로 프롬프트를 이어 쓰게 하고
greedy로 문제당 답변 한 개를 생성합니다. GPU 서버에서는 생성 코드를 실행하지 않습니다.

```bash
uv pip install -r evaluation/requirements.txt
uv run python -m evaluation --tasks humaneval mbpp --generate-only \
  --device cuda --output-dir evaluation/results/coding \
  --output evaluation/results/coding/report.json
```

- 시험 실행은 위 명령에 `--limit 2`를 추가합니다. 같은 명령에서 제한을 빼면 완료한 문항을 건너뜁니다.
  모델·정밀도·생성 설정을 바꾸면 새 출력 폴더를 지정하세요. 동일 폴더에 병렬로 쓰지 마세요.
- `--code-max-tokens` 기본값은 1024입니다. `--generate-only`는 코드 과제만 허용하는 확인 옵션입니다.
  다른 평가와 함께 실행해도 코드 과제는 파일 저장까지만 수행합니다.
- 공식 파일은 `~/.cache/dmtllm/evalplus`에 캐시하고 SHA-256을 검증합니다.
  오프라인 서버는 `--code-cache`에 `HumanEvalPlus.jsonl.gz`, `MbppPlus.jsonl.gz`를 미리 넣으세요.
- 결과는 한 줄에 `task_id`와 전체 Python 소스 `solution`을 담은 `humaneval.jsonl`, `mbpp.jsonl`입니다.
  `*.meta.json`은 재개용입니다. 채점에 가중치와 토크나이저는 필요 없습니다.
- 전체 생성 후 아래 명령으로 중복·누락을 검사합니다. Python 표준 라이브러리만 사용합니다.

```bash
python evaluation/code_eval.py --input-dir evaluation/results/coding
```

### 별도 CPU 환경에서 채점

**생성 코드는 신뢰할 수 없습니다.** 채점기는 자체 샌드박스를 제공하지 않습니다.
폐기 가능한 별도 VM에서 비관리자 계정을 사용하고, 자격증명·공유 디스크·호스트 소켓 없이
CPU·메모리·실행 시간을 제한하세요. 패키지와 공식 데이터를 준비한 뒤 네트워크를 차단하세요.
가상환경이나 EvalPlus의 코드 정제만으로 실행 환경이 격리되지는 않습니다.

채점 환경에는 `code_eval.py`, `requirements-evalplus.txt`와 `samples/` 아래의 두 JSONL만 옮깁니다.
아래 준비 단계는 생성 답변을 읽지 않습니다.

```bash
uv venv --python 3.11
uv pip install -r requirements-evalplus.txt
.venv/bin/python -c 'from evalplus.data import get_human_eval_plus, get_mbpp_plus; print(len(get_human_eval_plus()), len(get_mbpp_plus()))'
```

네트워크 차단 후 같은 계정에서 실행합니다.

```bash
.venv/bin/python code_eval.py --input-dir samples --output-dir scores \
  --workers 2 --allow-code-execution
```

한 과제만 채점할 때는 `--tasks humaneval` 또는 `--tasks mbpp`를 지정합니다.
채점기는 기존 결과 재사용을 막기 위해 새 출력 폴더를 만듭니다. 공식 sanitize 처리 후
기본 테스트 통과율 `pass@1`과 기본·추가 테스트를 모두 통과한 비율 `plus_pass@1`을
`scores/scores.json`에 0~1로 저장합니다. 일부 문항만 생성한 파일은 채점할 수 없습니다.

## 수학·다국어 지식·장문맥

```bash
uv run python -m evaluation --tasks mmlu kmmlu haerae --num-fewshot 5 \
  --output evaluation/results/knowledge.json
uv run python -m evaluation --tasks global_mmlu --languages all --num-fewshot 5 \
  --output evaluation/results/global_mmlu.json
uv run python -m evaluation --tasks gsm8k mgsm --languages all --num-fewshot 8 \
  --output evaluation/results/math.json
```

- `haerae`는 한국어 HAE-RAE 5개 분야입니다. `global_mmlu`는 Global-MMLU Full에서
  DMTLLM 대상 언어 중 태국어를 제외한 14개 언어를 지원합니다. 기본 언어는 한국어입니다.
- `mgsm`은 각 언어로 풀이 예시를 제시하는 native CoT입니다. 기본 영어이며
  `all`은 en, zh, ja, th, ru, es, fr, de입니다. GSM8K와 MGSM은 기본 8-shot,
  최대 256토큰 greedy 생성입니다. 지정 형식에서 추출한 정답률 `strict-match`와
  완화된 숫자 추출 정답률 `flexible-extract`를 구분합니다.
- 언어별 결과와 단순 평균을 저장합니다. 여러 다국어 과제에서 `--languages all`은
  각 과제의 지원 언어를 모두 사용합니다. 개별 언어를 지정하면 공통 지원 언어여야 합니다.

```bash
# RULER 실행 확인
uv run python -m evaluation --tasks ruler --lengths 4096 --ruler-tasks niah_single_1 \
  --limit 1 --output evaluation/results/ruler_smoke.json
# 전체 13개 하위 과제
uv run python -m evaluation --tasks ruler --lengths 4096 8192 16384 32768 \
  --output evaluation/results/ruler.json
```

lm-eval RULER의 기본 길이는 4096이며 0-shot으로 실행합니다. 각 모델의 토크나이저로
길이별 데이터를 만듭니다. 최초 실행에는 NLTK punkt_tab과 일부 과제의 외부 QA 자료가
필요합니다. `--limit`은 길이·하위 과제별 추론 수만 제한하며 데이터 준비 단계에서는
500문항을 만들 수 있습니다. 전체 4개 길이는 총 26,000회 생성하므로 작은 시험부터 권장합니다.
하위 과제별로 결과를 저장하며 `macro_score`는 실행한 과제의 단순 평균입니다.
`full_suite`가 false인 결과는 전체 RULER 점수로 보고하지 마세요.

DMTLLM의 생성 평가에는 요청별 GQA KV 캐시를 사용합니다. 입력은 256토큰씩 처리하고
이후 한 토큰씩 추가합니다. 로컬 윈도우, 글로벌 attention, 학습된 sink, YaRN 회전과
μP readout을 유지합니다. 학습·데모 서버 경로는 변경하지 않습니다.

## 학습 중 고정 validation

학습과 분리한 검증 데이터에서 seed **10042**로 구간을 고정합니다.

| 평가 | 주기 | Targets |
|---|---|---:|
| 전체 4K anchor | **256 updates**, 단계 종료·정상 중단 | **1,048,576** |
| Group별 4K | **1,024 updates**, 단계 종료 | Group당 최대 **131,072** |
| 현재 8K/16K/32K 문서 내부 validation | 확장 단계의 전체 평가 시점 | 길이별 최대 **1,048,576** |
| 현재 길이의 group별 문서 내부 validation | 확장 단계의 group 평가 시점·단계 종료 | Group당 최대 **131,072**, 실제 공급량으로 제한 |

실제 unique window 수로 cap을 제한하고 작은 group을 반복 추출해 채우지 않습니다.
EXP20에서 준비한 4K group 평가 합계는 **5,386,240 targets**이며 8K/16K/32K group
평가는 각각 **4,374,528 / 3,964,928 / 2,916,352 targets**입니다. EXP20의 계획 평가량은
**961,032,192 targets**였습니다. EXP21은 확장 단계 update 수가 늘어나므로 새 준비 결과와
평가 시점에 맞춰 전체 평가량을 다시 계산합니다. Token 비율은 경과 시간 비율과 다릅니다.
언어·도메인별 loss와 실제 평가량을 함께 기록합니다.

[최종 학습기](../training/yarn_training.py)가 [고정 window](../training/ordered_data.py)를 평가합니다.
주기는 [YaRN 설정](../configs/exp21_pretraining_100b_yarn.json)을 따릅니다.
네이티브 추론은 [YaRN 로더](../training/yarn_export.py)와 [생성기](../training/generation.py)를 사용합니다.

## 학습 후 품질 확인

15개 언어의 언어모델링·지식·추론, 코드 생성과 데이터 오염 여부를 평가합니다.
서로 다른 tokenizer·언어의 perplexity를 단순히 하나의 순위로 해석하지 않습니다.
4K 품질 유지와 4K/8K/16K/32K 실제 생성, 여러 위치의 passkey/needle 검색을
단계별 export로 확인합니다. PI factor·local/global mask·sink·readout 및 input+output
길이 제한도 같은 추론 계약을 사용합니다.

장문맥 평가 구성은 Hsieh et al. (2024)의
[RULER: What's the Real Context Size of Your Long-Context Language Models?](https://arxiv.org/abs/2404.06654)와
[공식 구현](https://github.com/NVIDIA/RULER)을 참고합니다. 현재 RULER 점수나 32K
품질 통과를 주장하지 않습니다. Max-context 설정·forward 성공·CPU/GPU 수치 검사는
학습한 모델의 검색·추론 능력을 대신하지 않습니다. 출처는 [참고 문헌 E1](../REFERENCES.md)에 정리합니다.
