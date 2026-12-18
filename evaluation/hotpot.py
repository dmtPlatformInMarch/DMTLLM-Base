"""Use the pinned HotpotQA mirror adopted upstream after the CMU URL failed."""

import hashlib
import json
from functools import lru_cache
from pathlib import Path

from datasets import Dataset, Split
from huggingface_hub import hf_hub_download
from lm_eval.tasks._yaml_loader import load_yaml
from lm_eval.tasks.ruler import qa_utils


REVISION = "7e54db4656209750ff487f6fdf8e39a66dba136b"
SHA256 = "e3da074df24e8369009918aa5cdbdd254dadcde4c63f7569d36afd6f2268caa8"


@lru_cache(maxsize=1)
def load_questions():
    path = hf_hub_download("namlh2004/hotpotqa", "hotpot_dev_distractor_v1.json",
                           repo_type="dataset", revision=REVISION)
    raw = Path(path).read_bytes()
    if hashlib.sha256(raw).hexdigest() != SHA256:
        raise ValueError(f"HotpotQA checksum mismatch: {path}")
    data = json.loads(raw)
    # Match lm_eval 0.4.12 read_hotpotqa's document order and original question order.
    def paragraphs(row):
        return [title + "\n" + "".join(sentences) for title, sentences in row["context"]]

    docs = sorted({doc for row in data for doc in paragraphs(row)})
    indices = {doc: index for index, doc in enumerate(docs)}
    questions = [{"query": row["question"], "outputs": [row["answer"]],
                  "context": [indices[doc] for doc in paragraphs(row)]} for row in data]
    return questions, docs


def hotpot_dataset(tokenizer, max_seq_lengths, **kwargs):
    questions, docs = load_questions()
    rows = [row for length in max_seq_lengths for row in
            qa_utils.get_dataset(tokenizer, docs, questions, max_seq_length=length)]
    return {"test": Dataset.from_list(rows, split=Split.TEST)}


def task_config():
    config = load_yaml(Path(qa_utils.__file__).with_name("qa_hotpot.yaml"))
    config["custom_dataset"] = hotpot_dataset
    return config
