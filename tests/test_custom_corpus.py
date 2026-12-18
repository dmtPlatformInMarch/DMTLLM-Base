"""Public corpus workflow, using a local tokenizer and no downloaded weights."""

import contextlib
import gzip
import io
import json
from pathlib import Path
import struct
from tempfile import TemporaryDirectory
import unittest

import torch
from tokenizers import Tokenizer, models, pre_tokenizers

from training.custom import configure
from training.final_config import FinalConfig
from training.final_data import prepare
from training.long_document_audit import file_hash
from training.pack_corpus import pack
from training.yarn_config import YarnConfig
from training.yarn_training import run_yarn


class CustomCorpusTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.train = self.root / "train"
        self.val = self.root / "validation"
        self.dataset = self.root / "packed"
        self.output = self.root / "experiment"
        self.tokenizer = self.root / "tokenizer.json"
        tok = Tokenizer(models.WordLevel({"[UNK]": 0, "ko": 1, "en": 2, "<|end_of_text|>": 3}, unk_token="[UNK]"))
        tok.pre_tokenizer = pre_tokenizers.Whitespace()
        tok.enable_truncation(max_length=8)
        tok.save(str(self.tokenizer))
        for group in ("ko", "en"):
            for folder in (self.train, self.val):
                (folder / group).mkdir(parents=True)
            with gzip.open(self.train / group / "a.jsonl.gz", "wt") as stream:
                for _ in range(10):
                    print(json.dumps({"body": (group + " ") * 128}), file=stream)
            (self.val / group / "b.txt").write_text("\n" + (group + " ") * 65)

    def build(self):
        return pack(self.train, self.val, self.tokenizer, self.dataset, field="body", shard_tokens=260)

    def test_packing_and_resume(self):
        self.assertEqual(self.build()["train"], {"tokens": 2580, "documents": 20})
        manifest = json.loads((self.dataset / "manifest.json").read_text())
        shards = manifest["splits"]["train"]["groups"]["ko"]["shards"]
        self.assertEqual(len(shards), 5)
        self.assertEqual((self.dataset / shards[0]["idx"]).read_bytes(), struct.pack("<QIIQII", 0, 129, 0, 129, 129, 0))
        self.assertEqual((self.dataset / shards[0]["bin"]).read_bytes(), (struct.pack("<I", 1)*128 + struct.pack("<I", 3))*2)
        self.assertEqual(file_hash(self.dataset / shards[0]["bin"]), shards[0]["bin_sha256"])
        with self.assertRaises(FileExistsError):
            self.build()
        configure(self.dataset, self.output, tiny=True, stage_steps=[2, 1, 1, 1], warmup=1, verify_bins=True)
        cfg = YarnConfig.from_json(self.output / "train.json")
        previous = torch.get_num_threads()
        self.addCleanup(torch.set_num_threads, previous)
        torch.set_num_threads(1)
        with contextlib.redirect_stdout(io.StringIO()):
            prepare(FinalConfig.from_json(self.output / "prepare.json"))
            self.assertEqual(run_yarn(cfg, device="cpu", max_steps=1)["step"], 1)
            result = run_yarn(cfg, device="cpu", resume=True)
        self.assertEqual((result["status"], result["tokens_seen"]), ("complete", 1280))
        self.assertTrue((self.output / "run/exports/extend32k/model.pt").exists())

    def test_bad_rows_and_split_overlap(self):
        bad = self.train / "ko/bad.jsonl"
        bad.write_text('{"body": null}\n')
        with self.assertRaisesRegex(ValueError, "bad.jsonl:1"):
            self.build()
        self.assertFalse(self.dataset.exists())
        with self.assertRaisesRegex(ValueError, "Repeated input"):
            pack(bad, bad, self.tokenizer, self.dataset)

    def test_verify_rejects_same_size_corruption(self):
        self.build()
        binary = next(self.dataset.rglob("*.bin"))
        with binary.open("r+b") as stream:
            stream.write(b"\xff")
        with self.assertRaisesRegex(ValueError, "bin SHA-256"):
            configure(self.dataset, self.output, tiny=True, stage_steps=[1]*4, verify_bins=True)

    def test_insufficient_windows_and_tokenizer_guard(self):
        self.build()
        with self.assertRaisesRegex(ValueError, "within-document windows of 32"):
            configure(self.dataset, self.output, tiny=True, stage_steps=[1, 1, 1, 14])
        self.assertFalse(self.output.exists())
        with self.assertRaisesRegex(ValueError, "stream windows"):
            configure(self.dataset, self.output, tiny=True, stage_steps=[100, 1, 1, 1])
        with self.assertRaisesRegex(ValueError, "original DMTLLM tokenizer"):
            configure(self.dataset, self.output, steps=1)
        (self.dataset / "tokenizer.json").write_text("{}")
        with self.assertRaisesRegex(ValueError, "Tokenizer hash"):
            configure(self.dataset, self.output, tiny=True, stage_steps=[1]*4)
