# DMTLLM Transformers export

Convert a trusted DMTLLM YaRN stage export into an
independent Transformers custom model. The original export is read-only.
Conversion and verification run locally and never upload artifacts.

## Convert

Use Python 3.12 with the project's PyTorch environment. The native reference
check also requires the project's μP package. Install the conversion dependencies
in an isolated environment to keep the training environment intact.

```bash
python -m venv --system-site-packages .venv-hf-export
source .venv-hf-export/bin/activate
python -m pip install -r hf_export/requirements.txt
python -m hf_export convert \
  --source training/runs/exp21_100b_32k_yarn/exports/extend32k \
  --output hf_export/outputs/DMTLLM
```

The converter checks the three source SHA-256 digests, reads the state dict
with `weights_only=True`, and preserves its precision. It uses a temporary
directory and refuses to overwrite an existing export. Pass a new path for
a second conversion. The released folder needs no `base.bsh`, native model
code, μP installation, or training checkpoint. Keep the original files for
native evaluation and reproducibility.

## Verify

```bash
# Optional for 16 GiB GPUs with fragmented memory during long-context checks
export PYTORCH_CUDA_ALLOC_CONF=roundup_power2_divisions:4,garbage_collection_threshold:0.72
HF_HUB_OFFLINE=1 python -m hf_export verify --device cuda --matched-chunks \
  --length 2049 --length 8192 --length 32768 \
  --report hf_export/outputs/parity.json
```

The default source and destination match the conversion example. For a faster
check omit the optional lengths. The verifier compares every state tensor,
including the tied output projection, checks tokenizer round trips, compares
all prompt logits without caching, and checks up to 16 greedy tokens per prompt
against the native KV cache. Extra lengths compare last-position logits on
repeated input tokens against the native cached prefill. The standard HF
comparison processes the whole prompt. With `--matched-chunks` a second HF
comparison uses the same 128-token prefill chunks and cache as the reference. They test numerical
behavior, not long-context retrieval quality. The report records max/mean
absolute error, minimum cosine similarity, top-1 agreement and generated IDs.
The check requires exact weights and greedy IDs, matching top-1 predictions
and cosine similarity of at least 0.9999. Backend and precision can affect
numerical agreement.

Run the small CPU regression suite from the repository root.

```bash
HF_HUB_OFFLINE=1 PYTHONPATH=tests python -m unittest test_hf_export
```

## Run the standalone model

Install PyTorch and the dependencies in `requirements.txt` from this folder.
Only enable custom code after reviewing the Python files. When loading from
the Hub, pin both calls to the same reviewed commit using `revision`.

```python
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

path = "hf_export/outputs/DMTLLM"
tokenizer = AutoTokenizer.from_pretrained(
    path, trust_remote_code=True, fix_mistral_regex=False,
)
model = AutoModelForCausalLM.from_pretrained(
    path, dtype="auto", device_map="auto", trust_remote_code=True,
)
inputs = tokenizer("인공지능이란", return_tensors="pt").to(model.device)
with torch.inference_mode():
    output = model.generate(**inputs, max_new_tokens=64, do_sample=False)
print(tokenizer.decode(output[0], skip_special_tokens=True))
```

The tokenizer keeps the original byte-level BPE and inserts no automatic
BOS/EOS. Transformers 4.57.6 can misidentify a large local vocabulary as
Mistral. Keep its optional regex rewrite disabled for DMTLLM. Left-pad batches.
This base checkpoint uses plain text completion and has no chat template.

The PyTorch implementation uses a 256-query block size, GQA and an explicit
zero-value sink. It scales only real Q/K scores via YaRN and applies the μP
readout multiplier before the tied output projection. For long prompts,
use `logits_to_keep=1` when calling the model directly if only the last logit
vector is needed. The default full forward produces logits for every token.
Generation uses a dynamic cache that retains the full KV history, including
for local layers. Static caches and returning full attention maps are
unsupported. Total prompt and generated length must fit the context window.

Only the contents of the converted model directory are distribution files.
Keep verification reports outside it. Include the [model card](../MODEL_CARD.md),
architecture diagram and [Apache 2.0 license](../LICENSE) with the weights.

## Reference checks

The BF16 conversion of update 95,367 produced identical final logits at
2,049, 8,192 and 32,768 tokens with matched 128-token cache chunks. Different
chunking produced a maximum absolute difference of 0.25. These comparisons
measure numerical parity. See [evaluation](../evaluation/README.md) for task results.

For the Hub model card, copy [the architecture figure](../monitoring/static/model-architecture.svg)
to `assets/model-architecture.svg` and use that path in the Hub README.
