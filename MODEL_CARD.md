---
license: apache-2.0
library_name: transformers
pipeline_tag: text-generation
language:
  - ko
  - en
  - zh
  - ja
  - ar
  - hi
  - th
  - ru
  - vi
  - es
  - fr
  - de
  - pt
  - id
  - it
datasets:
  - HuggingFaceFW/fineweb
  - HuggingFaceFW/fineweb-2
  - HuggingFaceTB/smollm-corpus
  - HuggingFaceTB/finemath
  - HuggingFaceFW/finepdfs-edu
  - allenai/peS2o
  - bigcode/starcoderdata
tags:
  - pytorch
  - multilingual
  - code
  - base-model
  - long-context
---

# DMTLLM 3.21B Base

[GitHub · Training, inference, and evaluation code](https://github.com/dmtPlatformInMarch/DMTLLM-Base)

This model is released as part of our research on multilingual language model pretraining.

DMTLLM is a **3.21-billion-parameter multilingual base language model** developed
by DMT Labs. We pretrained it from scratch on **approximately 100 billion
target tokens** of text in 15 natural languages and source code. During
pretraining, we extended the context window from **4,096 to 32,768 tokens**
in stages using YaRN.

We evaluated the final 32K base checkpoint after 95,367 updates.
See [Using the model](#using-the-model) for a text completion example.

## Model architecture

![DMTLLM architecture showing the 28-layer local/global decoder stack and the components of a decoder block](monitoring/static/model-architecture.svg)

| Component | Specification |
|---|---|
| Model type | Dense decoder-only Transformer |
| Parameters | 3,212,357,280 |
| Layers | 28 |
| Hidden size / FFN size | 3,072 / 8,192 |
| Attention heads | Grouped-query attention (24 query heads, 8 key/value heads, head dimension 128) |
| Attention pattern | Three local layers followed by one global layer, repeated seven times |
| Local window | 2,048 tokens, including the current position |
| Attention sink | Learnable zero-value sink in every local and global layer. One trainable scalar logit per query head per layer, for 672 sink logits in total |
| Normalization / FFN | Pre-RMSNorm / SwiGLU |
| Embeddings and readout | Tied weights with DMTLLM's output-only μP scaling. μP reference implementation: [Microsoft `mup`](https://github.com/microsoft/mup) |
| Position encoding | RoPE with θ = 10,000, extended with YaRN |
| Tokenizer | NFC-normalized byte-level BPE, vocabulary of 128,128 tokens |

Local layers attend to recent tokens, while global layers can attend to the
full causal prefix. Each query head has a learnable zero-value attention sink
that controls how much of the attention output to pass on. The Flex-LSE training
implementation computes attention over real tokens with FlexAttention and scales
the output by `sigmoid(LSE_real - sink_logit)`, where `LSE_real` is the log-sum-exp
of the allowed real-token logits. This gives the same result as including the
zero-value sink in the softmax denominator. The gating equivalence is derived
in [Fu et al. (2026), Section 3.1 and Appendix B.3](https://arxiv.org/html/2602.01203v3).

DMTLLM computes the gate in FP32 and preserves gradients through both the sink
logit and the query/key path.

## Training data

We set a pretraining target of **100 billion tokens** based on our research
objectives and available compute budget. This target covers all four stages
(4K, 8K, 16K, and 32K) and counts tokens used for next-token prediction.
Some source spans may appear in more than one stage.

We used the DMTLLM tokenizer to tokenize and pack data from the following sources.

| Corpus group | Source and scope |
|---|---|
| Natural language and educational English | FineWeb for general English, FineWeb-2 for 14 other languages, and the SmolLM-Corpus `fineweb-edu-dedup` subset for educational English |
| Code, documentation, and configuration | StarCoderData subsets covering programming languages, notebooks, markup, configuration, build files, and commit messages |
| Other data sources | Supplemental mathematics, PDF, and scholarly corpora, including FineMath 4+, FinePDFs-Edu, and peS2o v2 |

The natural languages are Korean, English, Chinese, Japanese, Arabic, Hindi,
Thai, Russian, Vietnamese, Spanish, French, German, Portuguese, Indonesian,
and Italian. Code sources include Python, JavaScript, TypeScript, Java, C,
C++, C#, Go, Rust, PHP, shell, SQL, and Ruby. Representation varies by
language and domain.

### Training data attribution

DMTLLM was trained on information from the following databases, each made available under the [Open Data Commons Attribution License 1.0](https://opendatacommons.org/licenses/by/1-0/).

- [FineWeb](https://huggingface.co/datasets/HuggingFaceFW/fineweb) and [FineWeb-2](https://huggingface.co/datasets/HuggingFaceFW/fineweb-2)
- [SmolLM-Corpus](https://huggingface.co/datasets/HuggingFaceTB/smollm-corpus), specifically the deduplicated [FineWeb-Edu](https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu) subset
- [FineMath](https://huggingface.co/datasets/HuggingFaceTB/finemath), [FinePDFs-Edu](https://huggingface.co/datasets/HuggingFaceFW/finepdfs-edu), and [peS2o](https://huggingface.co/datasets/allenai/peS2o)

We also used [StarCoderData](https://huggingface.co/datasets/bigcode/starcoderdata), subject to [The Stack Terms of Use](https://huggingface.co/datasets/bigcode/starcoderdata#terms-of-use-for-the-stack) and the original repository licenses. The training corpora are not distributed with the model. Rights in individual texts, papers and source files remain with their respective rights holders.

## Training recipe

| Stage | Context length | Target-token budget | Position encoding |
|---|---:|---:|---|
| Base pretraining | 4,096 | 77B | RoPE |
| Context extension | 8,192 | 4B | YaRN, factor 2 |
| Context extension | 16,384 | 6B | YaRN, factor 4 |
| Context extension | 32,768 | 13B | YaRN, factor 8 |

Pretraining covered **99,999,547,392 target tokens over 95,367 optimizer
updates**. Extension-stage updates mix **75% long-context
and 25% 4K targets** by token count. Long samples use contiguous spans within
single documents.

The recipe uses **one NVIDIA B200 (180 GB)**, BF16 autocast with FP32 model
parameters and Adam state, and AdamW with μP learning-rate scaling. Each
optimizer update covers **1,048,576 target tokens**. The 4K base learning rate
warms up to `1e-3` and decays to `1e-4`; the 8K and 16K stages hold `1e-4`,
and the 32K stage decays to `1e-5`. Training uses chunked loss recomputation
throughout and block activation checkpointing at 32K.

## Evaluation

### Selected benchmark results after 100B tokens of pretraining

All scores below are for **DMTLLM 3.21B Base** after approximately **100B
pretraining tokens**, before any instruction tuning. We evaluated the final
checkpoint (update 95,367) in BF16
using [LM Evaluation Harness](https://github.com/EleutherAI/lm-evaluation-harness)
v0.4.12 and the DMTLLM adapter.
Each score covers the full evaluation split of the listed task.

| Benchmark | Metric | Shots | Questions | Score (%) |
|---|---|---:|---:|---:|
| HellaSwag | `acc_norm` | 0 | 10,042 | 44.66 |
| PIQA | `acc` | 0 | 1,838 | 68.34 |
| ARC-Easy | `acc` | 0 | 2,376 | 53.07 |
| MMLU | `acc` | 5 | 14,042 | 24.47 |

`acc` reports accuracy using the total log-likelihood of each answer choice.
`acc_norm` normalizes the choice score by answer length before selecting an
answer. Use the same metric and shot count when comparing models.

The model scored above chance on the three zero-shot tasks, which cover
commonsense reasoning and basic science. Five-shot MMLU accuracy was close
to the 25% baseline for uniform guessing across four choices.

### Pretraining validation

At the end of each pretraining stage, we measured next-token cross-entropy
on a fixed 4K validation set and on held-out sequences matching the stage's
context length. Each evaluation covered **1,048,576 target tokens**. At the
4K stage, both columns report the same evaluation.

| Stage | Cumulative training tokens | Fixed 4K loss | Stage context loss |
|---|---:|---:|---:|
| 4K | 77B | 2.4663 | 2.4663 |
| 8K | 81B | 2.4649 | 2.3331 |
| 16K | 87B | 2.4687 | 2.3385 |
| 32K | 100B | 2.4627 | 2.3343 |

Loss on the fixed 4K set remained stable throughout context extension,
suggesting that the model preserved its short-context language modeling
performance. The stage-specific evaluations use different validation windows,
so their losses are not directly comparable across context lengths.

## Using the model

DMTLLM is a **base model** for multilingual text and code completion. Give
it a plain-text prompt to continue. It has no chat template.

### Load with Transformers

The Transformers export includes BF16 Safetensors weights, the tokenizer,
and the custom DMTLLM model code. You can run it without installing the
DMTLLM training repository or μP.

Install PyTorch for your hardware, then install the dependencies used for
the example.

```bash
python -m pip install "transformers==4.57.6" "accelerate>=1,<2" "safetensors>=0.4.3"
```

To load from [Hugging Face](https://huggingface.co/DMTLabs-AI/DMTLLM), use
`DMTLabs-AI/DMTLLM` as the model ID and select a revision containing the
weights and custom code.
For local inference, set `model_id` to the directory containing
`config.json`, `model.safetensors`, and the accompanying Python and tokenizer
files, such as `hf_export/outputs/DMTLLM`.

**Review the model code before enabling `trust_remote_code=True`.** This
option allows Transformers to execute Python files from the model repository.
For reproducible Hub downloads, pass the same reviewed commit hash as
`revision` to both `from_pretrained` calls.

```python
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

model_id = "hf_export/outputs/DMTLLM"
tokenizer = AutoTokenizer.from_pretrained(
    model_id,
    trust_remote_code=True,
    fix_mistral_regex=False,  # Preserve DMTLLM's original tokenization.
)
model = AutoModelForCausalLM.from_pretrained(
    model_id,
    dtype="auto",
    device_map="auto",
    trust_remote_code=True,
).eval()

prompt = "인공지능은 데이터를 바탕으로"
inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
with torch.inference_mode():
    output = model.generate(
        **inputs,
        max_new_tokens=64,
        do_sample=True,
        temperature=0.8,
        top_p=0.95,
        top_k=64,
    )

continuation = output[0, inputs["input_ids"].shape[1]:]
print(tokenizer.decode(continuation, skip_special_tokens=True))
```

The example prints only the newly generated text. For greedy decoding, set
`do_sample=False` and omit `temperature`, `top_p`, and `top_k`. The prompt
and generated tokens together must fit within **32,768 tokens**.

## Limitations

- This base checkpoint is trained for next-token prediction. Task-specific
  adaptation is needed for reliable instruction following or chat.
- Text may contain factual errors, repetition, bias, or harmful material.
  Review generated content and test generated code before use.
- **Answer-position bias.** On MMLU, the model selected option B on 8,589
  of 14,042 questions (61.17%). This skew makes it difficult to separate
  gaps in subject knowledge from sensitivity to the multiple-choice format.
- **Multilingual understanding.** Five-shot accuracy averaged close to chance
  on Belebele across 15 languages and Global-MMLU across 14 languages.
  The selected English benchmarks do not establish comparable performance
  in other languages.
- **Mathematical reasoning.** With eight examples per prompt, strict
  exact match was 1.52% on GSM8K and averaged 1.65% across eight MGSM
  languages. Even with flexible answer extraction, both scores remained
  below 3%.
- **Long context.** The model accepts up to 32,768 tokens.
  We have yet to establish reliable retrieval and reasoning across the full
  32K window.

### Pretraining data composition

Most pretraining text came from web crawls. We supplemented it with
educational materials, mathematics, scientific papers, and code. Within a
100B-token budget spread across 15 natural languages and code, the model
may have seen too few explanations of key concepts and worked examples
to apply that knowledge consistently across languages and tasks.

We hypothesize that this mix contributed to some of the observed gaps in
knowledge and reasoning. The current evaluations cannot isolate its effect
from those of training scale, model architecture, or question format.

## Future Work

We plan to continue pretraining beyond 100B tokens and compare the original
data mixture with one that includes more educational, scientific, and
domain-specific material.
Both runs would start from the same checkpoint and use the same number of
additional tokens.

We also plan to investigate the following questions.

- **Reasoning.** How does training on worked mathematical and logical
  problems affect the model's ability to solve new problems?
- **Multilingual understanding.** How does changing the token allocation
  across languages affect performance in low-resource languages?
- **Long context.** Which training examples help the model retrieve and
  combine information from distant parts of a document?
- **Post-training.** How does supervised fine-tuning affect instruction
  following and multilingual translation, starting with Korean and English?

## License

The DMTLLM 3.21B Base model weights and source code are licensed under the
[Apache License 2.0](https://www.apache.org/licenses/LICENSE-2.0).

The training datasets remain subject to their respective licenses and terms of use.
