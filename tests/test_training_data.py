import hashlib
import json
import struct
import tempfile
import unittest
from pathlib import Path

try:
    import numpy as np
    import torch
except ModuleNotFoundError as error:  # pragma: no cover - dependency gate
    raise unittest.SkipTest(f"training data tests require NumPy and PyTorch: {error}")

from training.data import (
    DEFAULT_TOKENIZER_SHA256,
    CausalLMCollator,
    PackedTokenDataset,
    build_packed_dataloader,
)
from hparam_search.data import PackedTokenStream


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_shard(root: Path, split: str, group: str, index: int, tokens: list[int]):
    directory = root / split / group
    directory.mkdir(parents=True, exist_ok=True)
    token_path = directory / f"shard-{index:06d}.bin"
    index_path = directory / f"shard-{index:06d}.idx"
    np.asarray(tokens, dtype="<u4").tofile(token_path)
    index_path.write_bytes(struct.pack("<QII", 0, len(tokens), 0))
    return {
        "index": index,
        "bin": str(token_path.relative_to(root)),
        "idx": str(index_path.relative_to(root)),
        "tokens": len(tokens),
        "documents": 1,
        "bin_bytes": token_path.stat().st_size,
        "idx_bytes": index_path.stat().st_size,
        "bin_sha256": sha256(token_path),
        "idx_sha256": sha256(index_path),
    }


def write_dataset(root: Path) -> None:
    en_shards = [
        write_shard(root, "train", "en", 0, [10, 11, 12, 13, 14, 15, 16, 17, 3]),
        write_shard(root, "train", "en", 1, [20, 21, 22, 23, 24, 3]),
    ]
    ko_shards = [
        write_shard(root, "train", "ko", 0, [30, 31, 32, 33, 3]),
    ]
    validation_shards = [
        write_shard(root, "validation", "en", 0, [40, 41, 42, 43, 3]),
    ]
    manifest = {
        "format": "dmt-token-stream",
        "version": 1,
        "completed": True,
        "dtype": "uint32",
        "byte_order": "little",
        "tokenizer": {
            "path": "tokenizer.json",
            "sha256": DEFAULT_TOKENIZER_SHA256,
            "vocab_size": 128_128,
            "end_of_text_id": 3,
        },
        "splits": {
            "train": {
                "tokens": 20,
                "documents": 3,
                "groups": {
                    "en": {
                        "domain": "natural-language",
                        "tokens": 15,
                        "documents": 2,
                        "shards": en_shards,
                    },
                    "ko": {
                        "domain": "natural-language",
                        "tokens": 5,
                        "documents": 1,
                        "shards": ko_shards,
                    },
                },
            },
            "validation": {
                "tokens": 5,
                "documents": 1,
                "groups": {
                    "en": {
                        "domain": "natural-language",
                        "tokens": 5,
                        "documents": 1,
                        "shards": validation_shards,
                    }
                },
            },
        },
    }
    (root / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")


class PackedTrainingDataTests(unittest.TestCase):
    def test_dataset_maps_windows_without_crossing_shards(self):
        with tempfile.TemporaryDirectory() as temporary_dir:
            root = Path(temporary_dir)
            write_dataset(root)
            dataset = PackedTokenDataset(root, split="train", sequence_length=4)

            self.assertEqual(len(dataset), 4)
            self.assertEqual(dataset.groups, ("en", "ko"))
            self.assertEqual(dataset[0].tolist(), [10, 11, 12, 13, 14])
            self.assertEqual(dataset[1].tolist(), [14, 15, 16, 17, 3])
            self.assertEqual(dataset[2].tolist(), [20, 21, 22, 23, 24])
            self.assertEqual(dataset[3].tolist(), [30, 31, 32, 33, 3])

            summary = dataset.summary()
            self.assertEqual(summary["samples"], 4)
            self.assertEqual(summary["usable_training_tokens"], 16)
            self.assertEqual(summary["groups"]["en"]["samples"], 3)

    def test_group_selection_collator_and_dataloader(self):
        with tempfile.TemporaryDirectory() as temporary_dir:
            root = Path(temporary_dir)
            write_dataset(root)
            dataset = PackedTokenDataset(
                root, split="train", sequence_length=4, groups=["en"]
            )
            batch = CausalLMCollator()([dataset[0], dataset[1]])
            self.assertTrue(
                torch.equal(
                    batch["input_ids"],
                    torch.tensor([[10, 11, 12, 13], [14, 15, 16, 17]]),
                )
            )
            self.assertTrue(
                torch.equal(
                    batch["labels"],
                    torch.tensor([[11, 12, 13, 14], [15, 16, 17, 3]]),
                )
            )

            loader = build_packed_dataloader(
                dataset,
                batch_size=2,
                shuffle=False,
                pin_memory=False,
                drop_last=False,
            )
            loaded = next(iter(loader))
            self.assertTrue(torch.equal(loaded["input_ids"], batch["input_ids"]))

    def test_checksum_and_manifest_validation(self):
        with tempfile.TemporaryDirectory() as temporary_dir:
            root = Path(temporary_dir)
            write_dataset(root)
            dataset = PackedTokenDataset(root, split="train", sequence_length=4)
            dataset.verify_checksums()
            dataset.validate_all_token_ids(chunk_tokens=3)

            token_path = root / "train" / "en" / "shard-000000.bin"
            with token_path.open("r+b") as output:
                output.seek(0)
                output.write(struct.pack("<I", 99))
            with self.assertRaisesRegex(ValueError, "checksum mismatch"):
                dataset.verify_checksums()

            manifest_path = root / "manifest.json"
            manifest = json.loads(manifest_path.read_text())
            manifest["tokenizer"]["sha256"] = "0" * 64
            manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "tokenizer SHA-256"):
                PackedTokenDataset(root, split="train", sequence_length=4)

    def test_mup_packed_sampler_reads_only_seeded_windows(self):
        with tempfile.TemporaryDirectory() as temporary_dir:
            root = Path(temporary_dir)
            write_dataset(root)
            stream = PackedTokenStream(
                root, sequence_length=4, groups=("en",)
            )
            first_generator = np.random.default_rng(123)
            second_generator = np.random.default_rng(123)
            first = stream.sample_batch(
                split="train",
                batch_size=3,
                sequence_length=4,
                generator=first_generator,
                device=torch.device("cpu"),
            )
            second = stream.sample_batch(
                split="train",
                batch_size=3,
                sequence_length=4,
                generator=second_generator,
                device=torch.device("cpu"),
            )

            self.assertTrue(torch.equal(first[0], second[0]))
            self.assertTrue(torch.equal(first[1], second[1]))
            self.assertEqual(first[0].shape, (3, 4))
            self.assertTrue(torch.equal(first[0][:, 1:], first[1][:, :-1]))
            self.assertEqual(stream.summary()["splits"]["train"]["samples"], 3)


if __name__ == "__main__":
    unittest.main()
