"""Offline conversion and inference on a tiny native model with nonzero sinks."""

import importlib.util
import json
from pathlib import Path
import tempfile
import unittest

import torch
from tokenizers import Tokenizer

from tiny_yarn import fixture
from training.long_document_audit import file_hash
from training.yarn_export import load_export


@unittest.skipUnless(importlib.util.find_spec("transformers"), "install hf_export/requirements.txt")
class HFExportTests(unittest.TestCase):
    def setUp(self):
        from hf_export.convert import convert
        from transformers import AutoModelForCausalLM, AutoTokenizer

        torch.manual_seed(123)
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        fixture(root)
        self.src, self.out = root / "base", root / "standalone"
        path = self.src / "tokenizer.json"
        tok = Tokenizer.from_file(str(path))
        tok.add_special_tokens(["<|pad|>"])
        tok.add_tokens([f"word{i}" for i in range(64 - tok.get_vocab_size())])
        tok.save(str(path))
        weights = self.src / "model.pt"
        state = torch.load(weights, weights_only=True)
        for name, value in state.items():
            if name.endswith("sink_logit"):
                value.normal_()
        torch.save(state, weights)
        meta = json.loads((self.src / "export.json").read_text())
        meta["tokenizer"]["sha256"] = file_hash(path)
        meta["weights_sha256"] = file_hash(weights)
        (self.src / "export.json").write_text(json.dumps(meta))
        convert(self.src, self.out)
        self.tok = AutoTokenizer.from_pretrained(self.out, local_files_only=True, trust_remote_code=True)
        self.model = AutoModelForCausalLM.from_pretrained(self.out, local_files_only=True, trust_remote_code=True)

    def test_forward_cache_and_tying(self):
        from transformers import AutoModel
        model = self.model
        native, _ = load_export(self.src, attention_backend="reference")
        self.assertIs(model.lm_head.weight, model.get_input_embeddings().weight)
        ids = torch.randint(0, 64, (2, 31))
        with torch.no_grad():
            expected = native(ids)["logits"]
            torch.testing.assert_close(model(ids).logits, expected)
            prefix = model(ids[:, :10])
            cached = model(ids[:, 10:], past_key_values=prefix.past_key_values)
            torch.testing.assert_close(cached.logits, expected[:, 10:], atol=2e-4, rtol=1e-4)
            base = AutoModel.from_pretrained(self.out, trust_remote_code=True, local_files_only=True)
            torch.testing.assert_close(base(ids).last_hidden_state, model.model(ids).last_hidden_state)
        with self.assertRaisesRegex(ValueError, "context"):
            model(torch.zeros(1, 129, dtype=torch.long))

    def test_generation_and_training(self):
        x = self.tok(["hello", "hello 1 2 3"], padding=True, return_tensors="pt")
        self.assertNotIn("token_type_ids", x)
        model = self.model
        batch = model.generate(**x, max_new_tokens=3, min_new_tokens=3)
        for i, text in enumerate(["hello", "hello 1 2 3"]):
            single = model.generate(**self.tok(text, return_tensors="pt"), max_new_tokens=3, min_new_tokens=3)
            self.assertEqual(single[0, -3:].tolist(), batch[i, -3:].tolist())
        model.generate(**x, max_new_tokens=3, num_beams=2)
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        model.train()
        result = model(**x, labels=x.input_ids)
        expected = torch.nn.functional.cross_entropy(result.logits[:, :-1].reshape(-1, 64),
                                                     x.input_ids[:, 1:].reshape(-1))
        torch.testing.assert_close(result.loss, expected)
        result.loss.backward()
        self.assertIsNotNone(model.model.layers[0].attention.sink_logit.grad)

    def test_source_integrity_and_overwrite_guard(self):
        from hf_export.convert import convert
        with self.assertRaises(FileExistsError):
            convert(self.src, self.out)
        (self.src / "tokenizer.json").write_text("{}")
        with self.assertRaisesRegex(ValueError, "Checksum mismatch"):
            convert(self.src, self.out.parent / "invalid")
        self.assertFalse((self.out.parent / "invalid").exists())
