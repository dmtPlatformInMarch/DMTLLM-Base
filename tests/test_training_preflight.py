"""Index boundaries, durable audit receipts, and measured-budget reporting."""

import contextlib
import io
import importlib.util
import json
import os
import shutil
import struct
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

try:
    import numpy
except ImportError as error:
    raise unittest.SkipTest(f"preflight audit tests require numpy: {error}")

from hparam_search.config import WidthFamily
from training.config import TrainingConfig
from training.long_document_audit import DEFAULT_PLAN, audit_dataset, file_hash, write_json
from training.preflight import main


LENGTHS = (4, 8, 16, 32)
TOKENIZER_SHA = json.loads(DEFAULT_PLAN.read_text())["data"]["tokenizer_sha256"]
DOCUMENTS = {
    "train": {"en": [[1, 4, 5, 8, 9], [16, 17, 32, 33, 65]], "ko": [[5, 9, 17, 33]]},
    "validation": {"en": [[5, 9, 33]], "ko": [[1, 5]]},
}


def fixture(root: Path):
    dataset = root / "packed"
    splits = {}
    for split, groups in DOCUMENTS.items():
        split_groups = {}
        for name, shards in groups.items():
            entries = []
            for index, lengths in enumerate(shards):
                directory = dataset / split / name
                directory.mkdir(parents=True, exist_ok=True)
                token_path, index_path = directory / f"shard-{index:06d}.bin", directory / f"shard-{index:06d}.idx"
                offset, token_bytes, index_bytes = 0, bytearray(), bytearray()
                for length in lengths:
                    token_bytes.extend(b"".join(struct.pack("<I", 4 + i % 100) for i in range(length - 1)))
                    token_bytes.extend(struct.pack("<I", 3))
                    index_bytes.extend(struct.pack("<QII", offset, length, 0))
                    offset += length
                token_path.write_bytes(token_bytes)
                index_path.write_bytes(index_bytes)
                entries.append({"index": index, "tokens": offset, "documents": len(lengths),
                                "bin": str(token_path.relative_to(dataset)), "idx": str(index_path.relative_to(dataset)),
                                "bin_bytes": len(token_bytes), "idx_bytes": len(index_bytes),
                                "idx_sha256": file_hash(index_path)})
            split_groups[name] = {"tokens": sum(s["tokens"] for s in entries),
                                  "documents": sum(s["documents"] for s in entries), "shards": entries}
        splits[split] = {"tokens": sum(x["tokens"] for x in split_groups.values()),
                         "documents": sum(x["documents"] for x in split_groups.values()), "groups": split_groups}
    manifest = {"format": "dmt-token-stream", "version": 1, "dtype": "uint32", "byte_order": "little",
                "completed": True, "tokenizer": {"sha256": TOKENIZER_SHA, "vocab_size": 128, "end_of_text_id": 3},
                "splits": splits}
    write_json(dataset / "manifest.json", manifest)
    family = WidthFamily(vocab_size=128, n_layers=4, head_dim=32, max_seq_len=64,
                         local_window=4, base_width=96, delta_width=192,
                         proxy_widths=(96, 192), target_width=192)
    model_path = root / "model.json"
    model_path.write_text(json.dumps({"family": family.to_dict(), "search": {"train_widths": [192]}}))
    base = root / "base.bsh"
    base.write_bytes(b"synthetic base-shape hash fixture; real smoke replaces this")
    config = TrainingConfig(model_config=str(model_path), base_shapes=str(base), dataset_root=str(dataset),
                            output_dir=str(root / "training"), width=192, sequence_length=4,
                            micro_batch_size=8, gradient_accumulation_steps=4, precision="fp32",
                            attention_backend="reference", loss_chunk_tokens=3)
    config_path = root / "config.json"
    write_json(config_path, config.to_dict())
    stages = [{"sequence_length": length, "long_micro_batch_size": 32 // length,
               "gradient_accumulation_steps": 4, "planned_tokens": 128,
               "long_channel_tokens": 128 if length == 4 else 96,
               "short_channel_tokens": 0 if length == 4 else 32} for length in LENGTHS]
    plan = {"format": "dmt-pretraining-design", "version": 1,
            "stages": stages, "budget": {"tokens_per_update": 128},
            "model": {"loss_chunk_tokens": 3, "precision": "fp32", "attention_backend": "reference",
                      "activation_checkpointing": True, "family": family.to_dict()},
            "optimizer": {"base_phase_peak_lr": config.learning_rate, "output_mult": config.output_mult},
            "data": {"manifest_sha256": file_hash(dataset / "manifest.json"), "tokenizer_sha256": TOKENIZER_SHA,
                     "source_train_tokens": splits["train"]["tokens"],
                     "groups": {name: {"source_4k_windows": sum((sum(shard) - 1) // 4 for shard in shards)}
                                for name, shards in DOCUMENTS["train"].items()}},
            "hardware": {"gpu": "NVIDIA B200", "torch_version": "synthetic-test-runtime"},
            "planning": {"measured_4k_train_tokens_per_second": 32.0},
            "required_implementation": ["synthetic fixture, not GPU measurement"]}
    plan_path = root / "plan.json"
    write_json(plan_path, plan)
    return dataset, config_path, plan_path


def arguments(root, command="run", *extra):
    return [command, "--config", str(root / "config.json"), "--plan", str(root / "plan.json"),
            "--output-dir", str(root / "preflight"), "--warmup-microbatches", "1",
            "--measure-microbatches", "2", "--no-trace", "--available-days", "2", *extra]


def synthetic_child(command, log):
    """Orchestration fixture only; these numbers are never real GPU results."""
    destination = Path(command[command.index("--output-dir") + 1])
    output = destination.parents[2]
    state = json.loads((output / "preflight.json").read_text())
    identity = state["identity"]
    length = command[command.index("--sequence-length") + 1]
    config = identity["profile_configs"][length]
    tps = {"8": 12.0, "16": 8.0, "32": 4.0}[length]
    tail = 0.1
    micro = (128 / tps - tail) / config["gradient_accumulation_steps"]
    profile = {"format": "dmt-training-profile", "version": 2, "config": config,
               "family": identity["family"], "implementation_sha256": identity["profile_sources"],
               "input_hashes": identity["input_hashes"],
               "dataset": {"manifest_sha256": identity["manifest_sha256"]},
               "profiling": {**identity["profiling"], "freeze_sink": False, "record_shapes": False},
               "measurements": [{"wall_seconds": micro, "loss": 1.0, "update_tail": {"wall_seconds": tail}}
                                for _ in range(identity["profiling"]["measure_microbatches"])],
               "estimate": {"tokens_per_second": tps, "seconds_per_update": 128 / tps, "tokens_per_update": 128},
               "memory_without_profiler": {"peak_allocated_bytes": 100, "peak_reserved_bytes": 200},
               "runtime": {"device": "cuda:0", "gpu_name": "NVIDIA B200", "torch_version": "synthetic-test-runtime"}}
    write_json(destination / "summary.json", profile)
    log.write_text("synthetic profile fixture\n")
    return 0


class LongDocumentAuditTests(unittest.TestCase):
    def test_threshold_plus_one_and_document_vs_stream_capacity(self):
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            dataset, _, _ = fixture(root)
            # Audit must never open the token content, even for EOT-only documents.
            original = Path.open

            def read_only_index(path, *args, **kwargs):
                if path.suffix == ".bin":
                    self.fail("audit opened the token file")
                return original(path, *args, **kwargs)

            with patch.object(Path, "open", read_only_index):
                report = audit_dataset(dataset, root / "audit", lengths=LENGTHS, chunk_records=1)
            self.assertFalse(report["verification"]["eot_tokens_checked"])
            self.assertEqual(report["verification"]["index_checksums_verified"], 5)
            for split, groups in DOCUMENTS.items():
                flat = [n for shards in groups.values() for lengths in shards for n in lengths]
                self.assertEqual(report["splits"][split]["source_tokens"], sum(flat))
                for length in LENGTHS:
                    stats = report["splits"][split]["contexts"][str(length)]
                    self.assertEqual(stats["eligible_documents"], sum(n >= length + 1 for n in flat))
                    self.assertEqual(stats["document_windows"], sum((n - 1) // length for n in flat))
                    self.assertEqual(stats["stream_windows"], sum((sum(shard) - 1) // length
                                                               for shards in groups.values() for shard in shards))
            self.assertGreater(report["splits"]["train"]["contexts"]["4"]["stream_windows"],
                               report["splits"]["train"]["contexts"]["4"]["document_windows"])

    def test_interruption_keeps_complete_shards_and_resume_reuses_them(self):
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            dataset, _, _ = fixture(root)

            def interrupt(row):
                if row["event"] == "audit_shard_done":
                    raise KeyboardInterrupt

            with self.assertRaises(KeyboardInterrupt):
                audit_dataset(dataset, root / "audit", lengths=LENGTHS, progress=interrupt)
            report = audit_dataset(dataset, root / "audit", lengths=LENGTHS, resume=True)
            self.assertEqual(report["shards_reused"], 1)
            self.assertEqual(report["shards_scanned"], 4)
            with patch("training.long_document_audit._scan_index", side_effect=AssertionError("rescanned")):
                again = audit_dataset(dataset, root / "audit", lengths=LENGTHS, resume=True)
            self.assertEqual(again["shards_reused"], 5)
            self.assertEqual(again["splits"], report["splits"])

    def test_resume_rejects_changed_files_and_settings(self):
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            dataset, _, _ = fixture(root)
            audit_dataset(dataset, root / "audit", lengths=LENGTHS)
            with self.assertRaisesRegex(ValueError, "settings/manifest"):
                audit_dataset(dataset, root / "audit", lengths=(4,), resume=True)
            path = dataset / "train/en/shard-000000.idx"
            info = path.stat()
            os.utime(path, ns=(info.st_atime_ns, info.st_mtime_ns + 1_000_000))
            with self.assertRaisesRegex(ValueError, "shard changed"):
                audit_dataset(dataset, root / "audit", lengths=LENGTHS, resume=True)

    def test_corrupt_flags_offsets_lengths_and_checksums_fail(self):
        for kind in ("flags", "gap", "overflow", "zero", "checksum"):
            with self.subTest(kind=kind), TemporaryDirectory() as temporary:
                root = Path(temporary)
                dataset, _, _ = fixture(root)
                path = dataset / "train/en/shard-000000.idx"
                data = bytearray(path.read_bytes())
                if kind == "flags":
                    struct.pack_into("<I", data, 12, 1)
                elif kind == "gap":
                    struct.pack_into("<Q", data, 16, 2)
                elif kind == "overflow":
                    struct.pack_into("<Q", data, 0, 2**64 - 1)
                elif kind == "zero":
                    struct.pack_into("<I", data, 8, 0)
                else:
                    manifest_path = dataset / "manifest.json"
                    manifest = json.loads(manifest_path.read_text())
                    manifest["splits"]["train"]["groups"]["en"]["shards"][0]["idx_sha256"] = "0" * 64
                    write_json(manifest_path, manifest)
                path.write_bytes(data)
                with self.assertRaises(ValueError):
                    audit_dataset(dataset, root / "audit", lengths=LENGTHS, chunk_records=1)


class PreflightRunnerTests(unittest.TestCase):
    def test_percent_rebudgets_saved_measurements_without_rerunning(self):
        with TemporaryDirectory() as temporary, contextlib.redirect_stdout(io.StringIO()):
            root = Path(temporary)
            dataset, _, _ = fixture(root)
            with patch("training.preflight._run_child", side_effect=synthetic_child):
                main(arguments(root))
            original = json.loads((root / "plan.json").read_text())
            with patch("training.preflight._run_child", side_effect=AssertionError("reran profiler")):
                main(arguments(root, "run", "--resume", "--data-percent", "100"))
            report = json.loads((root / "preflight/summary.json").read_text())
            selected = json.loads((root / "preflight/selected_plan.json").read_text())
            expected = original["data"]["source_train_tokens"] // 128 * 128
            self.assertEqual(report["budget"]["planned_tokens"], expected)
            self.assertEqual(sum(x["planned_tokens"] for x in report["stage_budgets"]), expected)
            self.assertEqual(selected["data_selection"]["data_percent"], "100")
            self.assertEqual(json.loads((root / "plan.json").read_text()), original)
            shutil.rmtree(dataset)
            main(arguments(root, "summarize", "--data-percent", "0"))
            report = json.loads((root / "preflight/summary.json").read_text())
            self.assertEqual(report["status"], "DISABLED")
            self.assertEqual(report["budget"]["planned_tokens"], 0)
            self.assertFalse(report["ready_for_budget_review"])

    def test_zero_skips_work_and_resume_keeps_the_selected_percent(self):
        with TemporaryDirectory() as temporary, contextlib.redirect_stdout(io.StringIO()):
            root = Path(temporary)
            fixture(root)
            with (patch("training.preflight.audit_dataset", side_effect=AssertionError("audited")),
                  patch("training.preflight._run_child", side_effect=AssertionError("profiled"))):
                self.assertEqual(main(arguments(root, "run", "--data-percent", "0")), 0)
                self.assertEqual(main(arguments(root, "run", "--resume")), 0)
            state = json.loads((root / "preflight/preflight.json").read_text())
            self.assertEqual(state["status"], "disabled")
            self.assertEqual(state["data_percent"], "0")
            self.assertEqual(state["profiles"], {})

    @unittest.skipUnless(importlib.util.find_spec("torch") and importlib.util.find_spec("mup"),
                         "real profile smoke requires torch and mup")
    def test_real_cpu_audit_and_three_profile_subprocesses(self):
        from hparam_search.config import SearchConfig
        from hparam_search.mup_utils import write_base_shapes

        with TemporaryDirectory() as temporary, contextlib.redirect_stdout(io.StringIO()) as captured:
            root = Path(temporary)
            _, config_path, _ = fixture(root)
            config = TrainingConfig.from_json(config_path)
            family = SearchConfig.from_json(Path(config.model_config)).family
            write_base_shapes(family, Path(config.base_shapes))
            with patch.dict(os.environ, {"OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"}):
                code = main(arguments(root, "run", "--device", "cpu", "--measure-microbatches", "1"))
            self.assertEqual(code, 0, captured.getvalue()[-6000:])
            report = json.loads((root / "preflight/summary.json").read_text())
            self.assertTrue(all(x["status"] == "complete" for x in report["profiles"].values()))
            self.assertIsNone(report["timing"])
            self.assertFalse(report["execution_ready"])

    def test_no_timing_without_user_baseline(self):
        with TemporaryDirectory() as temporary, contextlib.redirect_stdout(io.StringIO()):
            root = Path(temporary)
            fixture(root)
            path = root / "plan.json"
            plan = json.loads(path.read_text())
            plan["planning"] = {}
            path.write_text(json.dumps(plan))
            with patch("training.preflight._run_child", side_effect=synthetic_child):
                self.assertEqual(main(arguments(root)), 0)
            report = json.loads((root / "preflight/summary.json").read_text())
            self.assertIsNone(report["timing"])
            self.assertFalse(report["ready_for_budget_review"])
            self.assertTrue(any("--baseline-tps" in item for item in report["review_items"]))

    def test_run_resumes_without_repeating_profiles_and_summarizes_offline(self):
        with TemporaryDirectory() as temporary, contextlib.redirect_stdout(io.StringIO()):
            root = Path(temporary)
            dataset, _, _ = fixture(root)
            with patch("training.preflight._run_child", side_effect=synthetic_child) as child:
                self.assertEqual(main(arguments(root)), 0)
                self.assertEqual(child.call_count, 3)
            report = json.loads((root / "preflight/summary.json").read_text())
            self.assertEqual(report["status"], "MEASURED")
            self.assertFalse(report["execution_ready"])
            self.assertAlmostEqual(report["timing"]["total_train_days"] * 86400, 51)
            self.assertTrue(report["base_4k_capacity"]["aggregate_supply_sufficient"])
            with patch("training.preflight._run_child", side_effect=AssertionError("reran a profile")):
                self.assertEqual(main(arguments(root, "run", "--resume")), 0)
                shutil.rmtree(dataset)
                for name in ("model.json", "base.bsh", "config.json", "plan.json"):
                    (root / name).unlink()
                self.assertEqual(main(arguments(root, "summarize")), 0)

    def test_oom_retry_uses_new_attempt_and_keeps_successful_lengths(self):
        with TemporaryDirectory() as temporary, contextlib.redirect_stdout(io.StringIO()):
            root = Path(temporary)
            fixture(root)

            def fail_middle(command, log):
                if command[command.index("--sequence-length") + 1] == "16":
                    log.write_text("simulated CUDA OOM\n")
                    return 1
                return synthetic_child(command, log)

            with patch("training.preflight._run_child", side_effect=fail_middle):
                self.assertEqual(main(arguments(root)), 1)
            report = json.loads((root / "preflight/summary.json").read_text())
            self.assertIsNone(report["timing"])
            self.assertEqual(report["profiles"]["16"]["status"], "failed")
            with patch("training.preflight._run_child", side_effect=synthetic_child) as child:
                self.assertEqual(main(arguments(root, "run", "--resume")), 0)
                self.assertEqual(child.call_count, 1)
            state = json.loads((root / "preflight/preflight.json").read_text())
            self.assertEqual(state["profiles"]["16"]["attempt"], 2)
            self.assertIn("simulated CUDA OOM", (root / "preflight/profiles/16/attempt-001.log").read_text())
            self.assertTrue((root / "preflight/profiles/8/attempt-001/summary.json").exists())

    def test_changed_options_cannot_reuse_old_measurements(self):
        with TemporaryDirectory() as temporary, contextlib.redirect_stdout(io.StringIO()):
            root = Path(temporary)
            fixture(root)
            with patch("training.preflight._run_child", side_effect=synthetic_child):
                main(arguments(root))
            with self.assertRaisesRegex(ValueError, "resume plan/config/data/source/settings"):
                main(arguments(root, "run", "--resume", "--measure-microbatches", "3"))

    def test_invalid_profile_cannot_generate_a_deadline_estimate(self):
        with TemporaryDirectory() as temporary, contextlib.redirect_stdout(io.StringIO()):
            root = Path(temporary)
            fixture(root)
            with patch("training.preflight._run_child", side_effect=synthetic_child):
                main(arguments(root))
            path = root / "preflight/profiles/32/attempt-001/summary.json"
            profile = json.loads(path.read_text())
            profile["estimate"]["tokens_per_second"] *= 2
            write_json(path, profile)
            main(arguments(root, "summarize"))
            report = json.loads((root / "preflight/summary.json").read_text())
            self.assertEqual(report["profiles"]["32"]["status"], "invalid")
            self.assertIsNone(report["timing"])

    def test_budget_reduction_reserves_extension_first(self):
        with TemporaryDirectory() as temporary, contextlib.redirect_stdout(io.StringIO()):
            root = Path(temporary)
            fixture(root)
            with patch("training.preflight._run_child", side_effect=synthetic_child):
                main(arguments(root))
            main(arguments(root, "summarize", "--available-days", "0.0006"))
            report = json.loads((root / "preflight/summary.json").read_text())
            self.assertEqual(report["status"], "NEEDS_REVIEW")
            self.assertEqual(report["timing"]["maximum_4k_tokens_with_extension_reserved"], 0)
            self.assertFalse(report["timing"]["extension_alone_fits"])


if __name__ == "__main__":
    unittest.main()
