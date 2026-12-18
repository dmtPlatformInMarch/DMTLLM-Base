"""Keep small sink gradients and verify actual common-state AdamW updates."""

import json
import unittest
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

try:
    import torch
    import mup
except ImportError as error:
    raise unittest.SkipTest(f"LSE checks require torch and mup: {error}")

from model.sink_lse import lse_sink_attention, stable_sink_gate
from training.check_sink_lse import SinkCheckSettings
from training.sink_validation import run_sink_validation, tensor_comparison


def small_settings():
    return SinkCheckSettings(
        sequence_lengths=(17,), batch_sizes=(1,), head_dim=32,
        query_heads=3, kv_heads=1, local_window=8, model_width=192,
        model_sequence_length=9, model_local_window=4, model_vocab_size=128,
        optimizer_steps=2, learning_rates=(6e-4, 1e-6),
        benchmark_sequence_length=17, benchmark_width=192, warmup=1, repeats=1,
    )


class SinkLSETests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        self.addCleanup(torch._dynamo.reset)

    def test_gate_preserves_tiny_gradients_when_sigmoid_rounds_to_one(self):
        lse = torch.tensor([24.0, -24.0], requires_grad=True)
        sink = torch.zeros(2, requires_grad=True)
        gate = stable_sink_gate(lse, sink)
        grad_lse, grad_sink = torch.autograd.grad(gate.sum(), (lse, sink))
        reference = torch.sigmoid(lse.detach().double())
        expected_gradient = reference * (1 - reference)
        torch.testing.assert_close(gate.double(), reference, atol=1e-7, rtol=1e-6)
        torch.testing.assert_close(grad_lse.double(), expected_gradient, atol=1e-17, rtol=2e-6)
        torch.testing.assert_close(grad_sink, -grad_lse)
        self.assertTrue(bool((grad_lse > 0).all()))
        naive = torch.sigmoid(lse)
        naive_gradient, = torch.autograd.grad(naive.sum(), (lse,))
        self.assertEqual(float(naive_gradient[0]), 0.0)

    def test_small_absolute_error_does_not_hide_large_relative_gradient_error(self):
        metric = tensor_comparison(
            torch.tensor([1e-7]), torch.tensor([1.1e-6]),
            relative_limit=0.01, atol=2e-5, rtol=0.01,
        )
        self.assertEqual(metric["pointwise_close_fraction"], 1.0)
        self.assertFalse(metric["passed"])
        self.assertAlmostEqual(metric["relative_l2_error"], 10.0, places=5)

    def test_dense_oracle_gradients_and_real_muadamw_updates(self):
        with TemporaryDirectory() as temporary:
            output = Path(temporary) / "result.json"
            summary = run_sink_validation(small_settings(), device="cpu", precisions=("fp32",), output=output)
            self.assertEqual(summary["status"], "PASS")
            self.assertEqual(len(summary["input_checks"]), 2)
            self.assertEqual(len(summary["optimizer_checks"]), 8)
            self.assertEqual({row["checkpointing"] for row in summary["optimizer_checks"]}, {True, False})
            self.assertEqual({row["common_state_adam_steps"] for row in summary["optimizer_checks"]}, {0, 1})
            for row in summary["optimizer_checks"]:
                self.assertTrue(all(m["passed"] for m in row["aggregate"].values()))
                self.assertIn("layers.0.attention.sink_logit", row["per_parameter"])
                self.assertGreater(row["per_parameter"]["layers.0.attention.sink_logit"]["update"]["reference_l2"], 0)
                self.assertEqual(set(row["parameter_group_lrs"]), {row["learning_rate"], row["learning_rate"] / 2})
            self.assertEqual(json.loads(output.read_text())["status"], "PASS")
            self.assertFalse(list(Path(temporary).rglob("*.pt")))
            with self.assertRaises(FileExistsError):
                run_sink_validation(small_settings(), device="cpu", precisions=("fp32",), output=output)

    def test_missing_sink_gradient_fails_even_for_very_small_heads(self):
        def frozen(q, k, v, sink, **kwargs):
            return lse_sink_attention(q, k, v, sink.detach(), **kwargs) + 0 * sink.sum()

        with TemporaryDirectory() as temporary, patch("training.sink_validation.lse_sink_attention", side_effect=frozen):
            summary = run_sink_validation(
                small_settings(), device="cpu", precisions=("fp32",), output=Path(temporary) / "result.json",
            )
            self.assertEqual(summary["status"], "FAIL")
            self.assertFalse(summary["optimizer_checks"])
            head = summary["input_checks"][0]["comparisons"]["lse_gate"]["gradients"]["0.0001"]["sink_per_head"][0]
            self.assertLess(abs(head["reference"]), 1e-7)
            self.assertNotEqual(head["reference"], 0)
            self.assertFalse(head["passed"])

    def test_detached_lse_fails_qk_even_with_nonzero_sink_gradient(self):
        from model.sink_lse import _kernel, _real_mask

        def detached(q, k, v, sink, *, scale, window, backend):
            mask = _real_mask(q.shape[-2], window, str(q.device), False)
            out, lse = _kernel(backend)(q, k, v, mask, scale)
            return (out.float() * stable_sink_gate(lse.detach(), sink.view(1, -1, 1)).unsqueeze(-1)).to(out.dtype)

        with TemporaryDirectory() as temporary, patch("training.sink_validation.lse_sink_attention", side_effect=detached):
            summary = run_sink_validation(
                small_settings(), device="cpu", precisions=("fp32",), output=Path(temporary) / "result.json",
            )
            self.assertEqual(summary["status"], "FAIL")
            gradients = summary["input_checks"][0]["comparisons"]["lse_gate"]["gradients"]["1.0"]
            self.assertTrue(gradients["sink"]["passed"])
            self.assertFalse(gradients["Q"]["passed"])
            self.assertFalse(gradients["K"]["passed"])

    def test_errors_are_saved_as_errors(self):
        with TemporaryDirectory() as temporary, patch("training.sink_validation._input_case", side_effect=RuntimeError("no LSE backward")):
            output = Path(temporary) / "error.json"
            with self.assertRaisesRegex(RuntimeError, "no LSE backward"):
                run_sink_validation(small_settings(), device="cpu", precisions=("fp32",), output=output)
            saved = json.loads(output.read_text())
            self.assertEqual(saved["status"], "ERROR")
            self.assertIn("no LSE backward", saved["error"])

    def test_benchmark_completion_does_not_claim_numerical_pass(self):
        with TemporaryDirectory() as temporary:
            summary = run_sink_validation(
                small_settings(), command="benchmark", device="cpu", precisions=("fp32",),
                output=Path(temporary) / "benchmark.json",
            )
            self.assertEqual(summary["status"], "MEASURED")
            self.assertEqual(len(summary["benchmarks"]), 6)
            self.assertFalse(summary["input_checks"])
            self.assertTrue(all(row["mean"]["total_seconds"] > 0 for row in summary["benchmarks"]))

    @unittest.skipUnless(torch.cuda.is_available(), "B200/CUDA numerical gate requires a GPU")
    def test_cuda_2048_local_boundary_and_small_sink_gradients(self):
        from training.sink_validation import _input_case

        settings = SinkCheckSettings()
        row = _input_case(settings, torch.device("cuda", torch.cuda.current_device()), "bf16",
                          length=2065, batch=1, window=2048)
        self.assertTrue(row["passed"], row)


if __name__ == "__main__":
    unittest.main()
