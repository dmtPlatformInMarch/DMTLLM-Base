# DMTLLM 3.21B Base · 32K

[DMTLabs-AI/DMTLLM](https://huggingface.co/DMTLabs-AI/DMTLLM) · [한국어](README.md) · [Model card](MODEL_CARD.md)

DMTLLM is a **3.21B-parameter decoder trained from scratch on 100B tokens** spanning 15 languages and code. It completes plain text. Give it the beginning of a sentence or function, without a chat template. The prompt and continuation share 32,768 tokens.

| Goal | Start here | What you need |
|---|---|---|
| Explore the training loop | [Training and checkpoint recovery](#training-and-checkpoint-recovery) | Python 3.12, CUDA-capable GPU |
| Generate text | [Python example](#generate-text) or [web demo](demo/README.md) | A Transformers export |
| Study the model | [Architecture](model/ARCHITECTURE.md) and [decoder](model/decoder.py) | Source only |
| Train on your own data | [Packing and configuration](training/CUSTOM_DATA.md) · `python -m training.custom --help` | Train and validation TXT or JSONL files, tokenizer JSON |
| Run pretraining | [Training guide](training/README.md) and [data format](data/PACKED_DATASET_FORMAT.md) | Matching packed data, tokenizer and GPU |
| Evaluate or convert a model | [Benchmarks](evaluation/README.md) and [conversion](hf_export/README.md) | The corresponding model artifacts |

## Training and checkpoint recovery

Run from the repository root on Linux with a CUDA-capable NVIDIA GPU. The example uses a tiny model and synthetic data, so no weights or corpus downloads are needed. The commands below install PyTorch for CUDA 12.8.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.10.0 torchvision==0.25.0 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r requirements.txt
bash scripts/run_tiny_pretraining.sh
```

The [script](scripts/run_tiny_pretraining.sh) saves after one update and resumes through four stages. Look for `Training complete: 8 updates, 2048 targets`. Open `metrics.jsonl` in the printed directory for losses and `exports/` for each stage. The example uses lengths 4, 8, 16 and 32 **tokens**.

## Generate text

Git contains the implementation. Supply a local folder with `model.safetensors`, tokenizer, configuration and custom Python files at `hf_export/outputs/DMTLLM`, or change `model_id` below. You can [convert a native export](hf_export/README.md) from a completed stage.

Review the [configuration](hf_export/configuration_dmtllm.py) and [model](hf_export/modeling_dmtllm.py) in your chosen release first. `trust_remote_code=True` runs Python code from that release.

```bash
python -m pip install torch==2.10.0 -r hf_export/requirements.txt
```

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

The example prints only the new text. To load from the Hub, select a revision containing weights, set `model_id = "DMTLabs-AI/DMTLLM"` and pass the same reviewed full commit SHA as `revision` to both loaders.

## Architecture and pretraining

Each group of three local layers (2,048-token window) and one global layer repeats seven times. All 28 layers use grouped-query attention (24 query heads, 8 KV heads). Each query head learns a [zero-value attention sink](model/sink_lse.py) so it can assign probability mass to a zero vector. The model uses a [128,128-entry byte-level BPE](tokenizer/README.md).

EXP21 used one NVIDIA B200, BF16 autocast and μP-scaled AdamW. Each update covers 1,048,576 prediction targets. After 4K, each update mixes 75% long and 25% 4K targets.

![DMTLLM hybrid attention, learnable zero-value sinks and μP readout](monitoring/static/model-architecture.svg)

| Stage | Context | Position | Budget | Updates |
|---|---:|---|---:|---:|
| `base4k` | 4,096 | RoPE | 77B | 73,432 |
| `extend8k` | 8,192 | YaRN ×2 | 4B | 3,815 |
| `extend16k` | 16,384 | YaRN ×4 | 6B | 5,722 |
| `extend32k` | 32,768 | YaRN ×8 | 13B | 12,398 |

Inspect the full schedule with `python -m training.yarn_main describe`. The [training guide](training/README.md) covers data preparation, GPU training, monitoring and recovery. The default plan checks the exact source manifest. The original corpus and optimizer checkpoints are not distributed.

## Selected evaluation results

The native BF16 adapter scored the final checkpoint (95,367 updates, 99,999,547,392 targets) with lm-eval 0.4.12. See the [evaluation guide](evaluation/README.md) for commands and validation losses.

| Benchmark | Metric | Shots | Questions | Score (%) |
|---|---|---:|---:|---:|
| HellaSwag | `acc_norm` | 0 | 10,042 | 44.66 |
| PIQA | `acc` | 0 | 1,838 | 68.34 |
| ARC-Easy | `acc` | 0 | 2,376 | 53.07 |
| MMLU | `acc` | 5 | 14,042 | 24.47 |

DMTLLM is a base model without instruction tuning. See the model card for [detailed evaluation results](MODEL_CARD.md#evaluation) and [limitations](MODEL_CARD.md#limitations).

See [training data attribution](MODEL_CARD.md#training-data-attribution) for dataset sources and terms.

## License

The DMTLLM 3.21B Base source code and model weights are licensed under [Apache 2.0](LICENSE).
