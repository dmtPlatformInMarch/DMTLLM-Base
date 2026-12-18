"""A real tiny packed-data run must match uninterrupted training after resume."""

import json
import struct
import unittest
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory

try:
    import numpy as np
    import torch
    import mup
except ImportError as error:
    raise unittest.SkipTest(f"trainer tests require numpy, torch and mup: {error}")

from hparam_search.config import WidthFamily
from hparam_search.mup_utils import write_base_shapes
from training.checkpoint import latest_checkpoint
from training.config import TrainingConfig
from training.data import DEFAULT_TOKENIZER_SHA256
from training.trainer import run_training


def fixture(root: Path) -> TrainingConfig:
    family = WidthFamily(
        vocab_size=128, n_layers=4, head_dim=32, max_seq_len=16, local_window=4,
        base_width=96, delta_width=192, proxy_widths=(96, 192), target_width=192,
        dropout=0.1,
    )
    model_config = root / "model.json"
    model_config.write_text(json.dumps({"family": family.to_dict(), "search": {"train_widths": [96]}}))
    base = write_base_shapes(family, root / "base.bsh")
    dataset = root / "packed"
    splits = {}
    for split in ["train", "validation"]:
        groups = {}
        for offset, group in enumerate(["en", "ko"]):
            directory = dataset / split / group
            directory.mkdir(parents=True)
            token_path = directory / "shard-000000.bin"
            index_path = directory / "shard-000000.idx"
            (np.arange(97, dtype=np.uint32) + 7 * offset).astype("<u4").tofile(token_path)
            index_path.write_bytes(struct.pack("<QII", 0, 97, 0))
            groups[group] = {"tokens": 97, "documents": 1, "shards": [{
                "index": 0, "tokens": 97, "documents": 1,
                "bin": str(token_path.relative_to(dataset)), "idx": str(index_path.relative_to(dataset)),
                "bin_bytes": 388, "idx_bytes": 16,
            }]}
        splits[split] = {"tokens": 194, "documents": 2, "groups": groups}
    (dataset / "manifest.json").write_text(json.dumps({
        "format": "dmt-token-stream", "version": 1, "completed": True,
        "dtype": "uint32", "byte_order": "little",
        "tokenizer": {"vocab_size": 128, "end_of_text_id": 3, "sha256": DEFAULT_TOKENIZER_SHA256},
        "splits": splits,
    }))
    return TrainingConfig(
        model_config=str(model_config), dataset_root=str(dataset), base_shapes=str(base),
        output_dir=str(root / "full"), width=192, sequence_length=8,
        micro_batch_size=1, gradient_accumulation_steps=2,
        train_tokens=96, warmup_tokens=16, precision="fp32", attention_backend="reference",
        loss_chunk_tokens=7, log_interval=2, eval_interval=2, eval_tokens=16,
        group_eval_interval=4, group_eval_tokens=8, checkpoint_interval=2,
    )


def load_final(config):
    path = latest_checkpoint(Path(config.output_dir) / "checkpoints")
    return torch.load(path, map_location="cpu", weights_only=False)


class TrainingResumeTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)

    def test_cuda_default_device_is_resolved_before_set_device(self):
        from unittest.mock import patch

        for requested, expected_index in [("cuda", 1), ("cuda:0", 0), ("cuda:2", 2)]:
            with self.subTest(device=requested), TemporaryDirectory() as temporary:
                config = TrainingConfig(output_dir=temporary)

                def set_device(index):
                    # Match the failing API's requirement without needing a GPU.
                    self.assertIs(type(index), int)
                    self.assertEqual(index, expected_index)

                with (
                    patch("training.trainer.torch.cuda.is_available", return_value=True),
                    patch("training.trainer.torch.cuda.current_device", return_value=1) as current,
                    patch("training.trainer.torch.cuda.set_device", side_effect=set_device) as select,
                    patch("training.trainer.torch.cuda.is_bf16_supported", return_value=True),
                    patch("training.trainer._run_locked", return_value={"status": "started"}) as launch,
                ):
                    result = run_training(config, device=requested)
                self.assertEqual(result, {"status": "started"})
                select.assert_called_once_with(expected_index)
                self.assertEqual(launch.call_args.args[1], torch.device("cuda", expected_index))
                if requested == "cuda":
                    current.assert_called_once_with()
                else:
                    current.assert_not_called()

    def test_exact_resume_with_dropout_and_accumulation(self):
        with TemporaryDirectory() as temporary:
            config = fixture(Path(temporary))
            complete = run_training(config, device="cpu")
            self.assertEqual(complete["status"], "complete")
            expected = load_final(config)
            split_config = replace(config, output_dir=str(Path(temporary) / "split"))
            partial = run_training(split_config, device="cpu", max_steps=3)
            self.assertEqual(partial["step"], 3)
            self.assertEqual(partial["status"], "stopped")
            log = Path(split_config.output_dir) / "metrics.jsonl"
            with log.open("a") as output:
                output.write('{"step":999,"event":"train"}\n{"torn":')
            actual_state = run_training(split_config, device="cpu", resume=True)
            actual = load_final(split_config)
            self.assertEqual(actual_state["step"], 6)
            self.assertEqual(actual["tokens_seen"], 96)
            self.assertEqual(actual["sampler_rng"], expected["sampler_rng"])
            self.assertEqual(actual["scheduler"], expected["scheduler"])
            self.assertTrue(torch.equal(actual["torch_rng"], expected["torch_rng"]))
            for name, value in expected["model"].items():
                self.assertTrue(torch.equal(actual["model"][name], value), name)
            for index, values in expected["optimizer"]["state"].items():
                for name, value in values.items():
                    torch.testing.assert_close(actual["optimizer"]["state"][index][name], value, rtol=0, atol=0)
            self.assertEqual(actual["last_validation"], expected["last_validation"])
            self.assertEqual(len(list((Path(split_config.output_dir) / "checkpoints").glob("*.pt"))), 2)
            records = [json.loads(line) for line in log.read_text().splitlines()]
            self.assertNotIn(999, [row["step"] for row in records])
            self.assertTrue(any(row["event"] == "validation_groups" for row in records))
            self.assertEqual(actual["model"]["readout.weight"].data_ptr(), actual["model"]["token_embedding.weight"].data_ptr())

    def test_resume_rejects_changed_learning_rate_or_manifest(self):
        with TemporaryDirectory() as temporary:
            config = fixture(Path(temporary))
            run_training(config, device="cpu", max_steps=2)
            with self.assertRaisesRegex(ValueError, "does not match"):
                run_training(replace(config, learning_rate=3e-4), device="cpu", resume=True)
            manifest = Path(config.dataset_root) / "manifest.json"
            manifest.write_text(manifest.read_text() + "\n")
            with self.assertRaisesRegex(ValueError, "does not match"):
                run_training(config, device="cpu", resume=True)

    def test_resume_rejects_changed_lse_implementation(self):
        from unittest.mock import patch

        with TemporaryDirectory() as temporary:
            config = fixture(Path(temporary))
            run_training(config, device="cpu", max_steps=1)
            original = Path.read_bytes

            def changed_source(path):
                content = original(path)
                return content + b"\n# changed LSE implementation\n" if path.name == "sink_lse.py" else content

            with patch.object(Path, "read_bytes", changed_source):
                with self.assertRaisesRegex(ValueError, "does not match"):
                    run_training(config, device="cpu", resume=True)

    def test_existing_output_is_not_overwritten(self):
        with TemporaryDirectory() as temporary:
            config = fixture(Path(temporary))
            run_training(config, device="cpu", max_steps=1)
            with self.assertRaises(FileExistsError):
                run_training(config, device="cpu")

    def test_accumulation_matches_one_large_microbatch(self):
        with TemporaryDirectory() as temporary:
            config = fixture(Path(temporary))
            model_path = Path(config.model_config)
            payload = json.loads(model_path.read_text())
            payload["family"]["dropout"] = 0.0
            model_path.write_text(json.dumps(payload))
            config = replace(config, train_tokens=16, warmup_tokens=0, eps=1e-3)
            run_training(config, device="cpu")
            accumulated = load_final(config)
            large = replace(
                config, output_dir=str(Path(temporary) / "large"),
                micro_batch_size=2, gradient_accumulation_steps=1,
            )
            run_training(large, device="cpu")
            batched = load_final(large)
            self.assertEqual(accumulated["sampler_rng"], batched["sampler_rng"])
            for name, value in accumulated["model"].items():
                torch.testing.assert_close(batched["model"][name], value, rtol=1e-6, atol=1e-7, msg=name)

    def test_failed_checkpoint_write_preserves_previous_pointer(self):
        from unittest.mock import patch
        from training.checkpoint import save_checkpoint

        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            original = save_checkpoint(root, {"step": 1, "tokens_seen": 16}, keep=2)
            with patch("training.checkpoint.torch.save", side_effect=OSError("disk full")):
                with self.assertRaisesRegex(OSError, "disk full"):
                    save_checkpoint(root, {"step": 2, "tokens_seen": 32}, keep=2)
            self.assertEqual(latest_checkpoint(root), original)
            self.assertFalse(list(root.glob("*.part")))


if __name__ == "__main__":
    unittest.main()
