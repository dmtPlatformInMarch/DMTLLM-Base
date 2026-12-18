"""Profiler scopes must preserve checkpointed gradients and count self time once."""

import gzip
import json
import unittest
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

try:
    import torch
    import numpy
    import mup
except ImportError as error:
    raise unittest.SkipTest(f"profiling tests require torch, numpy and mup: {error}")

from hparam_search.config import SearchConfig
from model.decoder import TrainingDecoderLM
from training.profiling import ComponentRanges, event_tables, operator_table, run_profile
from test_training_resume import fixture


class TrainingProfilingTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)

    def test_scopes_preserve_loss_all_gradients_and_restore_functions(self):
        from torch.nn import functional as F

        with TemporaryDirectory() as temporary:
            config = fixture(Path(temporary))
            family = SearchConfig.from_json(Path(config.model_config)).family
            for checkpointing in (True, False):
                with self.subTest(activation_checkpointing=checkpointing):
                    model = TrainingDecoderLM(
                        family.shape(config.width, max_seq_len=8), attention_backend="reference",
                        activation_checkpointing=checkpointing, loss_chunk_tokens=3,
                    )
                    mup.set_base_shapes(model, config.base_shapes)
                    inputs = torch.arange(8).reshape(1, 8)
                    labels = inputs + 1
                    labels[0, 3] = -100
                    names = list(model.state_dict())
                    ce = F.cross_entropy
                    torch.manual_seed(123)
                    loss = model(inputs, labels)["loss"]
                    loss.backward()
                    expected = {name: parameter.grad.clone() for name, parameter in model.named_parameters()}
                    model.zero_grad(set_to_none=True)
                    torch.manual_seed(123)
                    with ComponentRanges(model) as ranges:
                        actual = model(inputs, labels)["loss"]
                        ranges.phase = "backward"
                        actual.backward()
                        self.assertFalse(ranges.open_ranges)
                    torch.testing.assert_close(actual, loss, rtol=0, atol=0)
                    for name, parameter in model.named_parameters():
                        torch.testing.assert_close(parameter.grad, expected[name], rtol=0, atol=0, msg=name)
                    self.assertIs(F.cross_entropy, ce)
                    self.assertEqual(names, list(model.state_dict()))
                    self.assertIs(model.readout.weight, model.token_embedding.weight)
                    self.assertTrue(any(p.grad.abs().sum() > 0 for n, p in model.named_parameters() if "sink_logit" in n))

    def test_exception_restores_temporary_cross_entropy_and_module_methods(self):
        from torch.nn import functional as F

        with TemporaryDirectory() as temporary:
            config = fixture(Path(temporary))
            family = SearchConfig.from_json(Path(config.model_config)).family
            model = TrainingDecoderLM(family.shape(config.width), attention_backend="reference")
            original = F.cross_entropy
            with self.assertRaisesRegex(RuntimeError, "interrupted"):
                with ComponentRanges(model):
                    raise RuntimeError("interrupted")
            self.assertIs(F.cross_entropy, original)
            self.assertNotIn("forward", model.readout.__dict__)
            self.assertFalse(model.readout._backward_hooks)

    def test_instrumented_compiled_flex_attention_backward(self):
        for backend in ("flex-test", "flex-lse-test"):
            with self.subTest(backend=backend):
                torch._dynamo.reset()
                self._check_instrumented_attention(backend)
        self.addCleanup(torch._dynamo.reset)

    def _check_instrumented_attention(self, backend):
        with TemporaryDirectory() as temporary:
            config = fixture(Path(temporary))
            family = SearchConfig.from_json(Path(config.model_config)).family
            # The aot_eager test backend exercises score-mod autograd without CUDA.
            from dataclasses import replace

            family = replace(family, dropout=0.0)
            model = TrainingDecoderLM(
                family.shape(config.width, max_seq_len=8), attention_backend=backend,
                activation_checkpointing=True, loss_chunk_tokens=7,
            )
            mup.set_base_shapes(model, config.base_shapes)
            tokens = torch.arange(8).reshape(1, 8)
            expected_loss = model(tokens, tokens + 1)["loss"]
            expected_loss.backward()
            gradients = {name: value.grad.clone() for name, value in model.named_parameters()}
            model.zero_grad(set_to_none=True)
            with ComponentRanges(model) as ranges:
                loss = model(tokens, tokens + 1)["loss"]
                ranges.phase = "backward"
                loss.backward()
                self.assertFalse(ranges.open_ranges)
            torch.testing.assert_close(loss, expected_loss, rtol=0, atol=0)
            for name, value in model.named_parameters():
                torch.testing.assert_close(value.grad, gradients[name], rtol=0, atol=0, msg=name)

    def test_exclusive_nearest_scope_avoids_double_counting_cuda_events(self):
        cpu, cuda = torch.autograd.DeviceType.CPU, torch.autograd.DeviceType.CUDA

        def event(name, parent=None, *, device=cpu, cpu_us=0, cuda_us=0):
            return SimpleNamespace(
                name=name, cpu_parent=parent, device_type=device,
                self_cpu_time_total=cpu_us, self_device_time_total=cuda_us,
                device_time_total=cuda_us, is_user_annotation=False,
                kernels=[SimpleNamespace(name="triton_kernel", duration=cuda_us)] if cuda_us else [],
            )

        root = event("DMT::backward_other", cpu_us=20)
        attention = event("DMT::attention.backward", root, cpu_us=10)
        mm = event("aten::mm", attention, cpu_us=30, cuda_us=2000)
        outer_add = event("aten::add_", root, cpu_us=5, cuda_us=1000)
        kernel = event("triton_kernel", device=cuda, cuda_us=3000)
        categories, kernels = event_tables([root, attention, mm, outer_add, kernel])
        rows = {row["category"]: row for row in categories}
        self.assertEqual(rows["attention.backward"]["cuda_self_ms"], 2)
        self.assertEqual(rows["backward_other"]["cuda_self_ms"], 1)
        self.assertAlmostEqual(sum(row["cpu_self_ms"] for row in categories), 0.065)
        self.assertEqual(sum(row["cuda_self_ms"] for row in categories), 3)
        self.assertEqual(kernels[0]["cuda_ms"], 3)

    def test_ngc_gpu_ranges_and_command_buffer_wait_do_not_inflate_cuda_work(self):
        from torch.autograd.profiler_util import FunctionEvent

        def event(index, name, *, device, duration, annotation=False):
            return FunctionEvent(
                index, name, thread=1, start_us=0, end_us=duration,
                device_type=device, use_device="cuda", is_user_annotation=annotation,
            )

        cpu, cuda = torch.autograd.DeviceType.CPU, torch.autograd.DeviceType.CUDA
        attention = event(1, "DMT::attention.backward", device=cpu, duration=1000, annotation=True)
        launch = event(2, "triton_tem_fused_zeros_2", device=cpu, duration=10)
        launch.cpu_parent = attention
        attention.cpu_children.append(launch)
        launch.append_kernel("triton_tem_fused_zeros_2", 0, 1000)
        # Include a linked GPU annotation as well as the real launched work.
        attention.append_kernel("DMT::attention.backward", 0, 1000)
        wait = event(3, "Command Buffer Full", device=cpu, duration=500)
        wait.append_kernel("triton_tem_fused_zeros_2", 0, 500)
        gpu_work = event(4, "triton_tem_fused_zeros_2", device=cuda, duration=1000)
        gpu_range = event(5, "DMT::attention.backward", device=cuda, duration=1000, annotation=True)
        graph_range = event(6, "## Call CompiledFxGraph abc ##", device=cuda, duration=1000)
        unknown_range = event(7, "custom annotation", device=cuda, duration=1000, annotation=True)
        events = [attention, launch, wait, gpu_work, gpu_range, graph_range, unknown_range]
        categories, kernels = event_tables(events)
        self.assertEqual(sum(row["cuda_ms"] for row in kernels), 1)
        self.assertEqual(sum(row["cuda_self_ms"] for row in categories), 1)
        waits = next(row for row in categories if row["category"] == "driver_wait")
        self.assertEqual(waits["cuda_self_ms"], 0)
        self.assertEqual(waits["cpu_self_ms"], 0.5)
        operators = operator_table(events)
        self.assertNotIn("Command Buffer Full", [row["operator"] for row in operators])
        self.assertEqual(sum(row["cuda_self_ms"] for row in operators), 1)

    def test_real_packed_cpu_profile_writes_results_without_training_output(self):
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            config = replace(fixture(root), embedding_weight_decay=0.0)
            output = root / "profile"
            summary = run_profile(
                config, output_dir=output, device="cpu", warmup_microbatches=1,
                measure_microbatches=1, profile_microbatches=1,
            )
            self.assertFalse(Path(config.output_dir).exists())
            self.assertFalse(list(root.rglob("*.pt")))
            self.assertEqual(summary["estimate"]["tokens_per_update"], 16)
            self.assertGreater(summary["estimate"]["tokens_per_second"], 0)
            self.assertEqual(summary["profiling"]["profile_microbatches"], 1)
            categories = {row["category"] for row in summary["categories"]}
            for name in ("attention.backward", "attention.recompute_forward", "lm_head.backward",
                         "loss_ce.backward", "ffn.backward", "optimizer"):
                self.assertIn(name, categories)
            saved = json.loads((output / "summary.json").read_text())
            self.assertEqual(saved["estimate"], summary["estimate"])
            self.assertIn("model/sink_lse.py", saved["implementation_sha256"])
            self.assertIn("hparam_search/optimizer_policy.py", saved["implementation_sha256"])
            self.assertTrue(saved["optimizer_policy"]["weights_tied"])
            self.assertEqual(saved["optimizer_policy"]["input_embedding_weight_decay"], 0.0)
            self.assertEqual(saved["optimizer_policy"]["output_weight_decay"], 0.0)
            with gzip.open(output / "trace.json.gz", "rt") as handle:
                self.assertIn("traceEvents", json.load(handle))
            for name in ("categories", "operators", "kernels"):
                self.assertTrue((output / f"{name}.csv").is_file())
            with self.assertRaises(FileExistsError):
                run_profile(config, output_dir=output, device="cpu")
            with self.assertRaisesRegex(ValueError, "separate"):
                run_profile(config, output_dir=Path(config.output_dir), device="cpu")

    def test_frozen_sink_is_labeled_and_overwrite_removes_only_known_outputs(self):
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            config = fixture(root)
            output = root / "profile"
            output.mkdir()
            (output / "trace.json.gz").write_bytes(b"stale trace")
            (output / "keep.txt").write_text("user notes")
            summary = run_profile(
                config, output_dir=output, device="cpu", warmup_microbatches=1,
                measure_microbatches=1, profile_microbatches=1,
                freeze_sink=True, trace=False, overwrite=True,
            )
            self.assertTrue(summary["profiling"]["freeze_sink"])
            self.assertGreater(summary["profiling"]["frozen_sink_parameters"], 0)
            self.assertFalse((output / "trace.json.gz").exists())
            self.assertEqual((output / "keep.txt").read_text(), "user notes")


if __name__ == "__main__":
    unittest.main()
