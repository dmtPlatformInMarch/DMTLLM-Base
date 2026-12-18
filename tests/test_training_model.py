"""Reference parity, learnable sinks and checkpointed chunk-loss gradients."""

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

try:
    import torch
    from mup import set_base_shapes
except ImportError as error:
    raise unittest.SkipTest(f"model tests require torch and mup: {error}")

from hparam_search.config import WidthFamily
from hparam_search.model import MuPDecoderLM
from hparam_search.mup_utils import write_base_shapes
from model.attention import sink_attention
from model.decoder import TrainingDecoderLM
from model.sink_lse import LSEAttention


class TrainingModelTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        self.addCleanup(torch._dynamo.reset)

    def test_lse_backend_preserves_initialization_and_checkpointed_gradients(self):
        family = WidthFamily(
            vocab_size=128, n_layers=4, head_dim=32, max_seq_len=32, local_window=8,
            base_width=96, delta_width=192, proxy_widths=(96, 192), target_width=192,
        )
        with TemporaryDirectory() as temporary:
            base = write_base_shapes(family, Path(temporary) / "base.bsh")
            shape = family.shape(192, output_mult=0.05, zero_query=False)
            for checkpointing in (True, False):
                with self.subTest(checkpointing=checkpointing):
                    models = []
                    rng_states = []
                    for backend in ("reference", "flex-lse-test"):
                        torch.manual_seed(42)
                        model = set_base_shapes(TrainingDecoderLM(
                            shape, attention_backend=backend, activation_checkpointing=checkpointing,
                            loss_chunk_tokens=7,
                        ), str(base))
                        models.append(model)
                        rng_states.append(torch.get_rng_state())
                    reference, actual = models
                    self.assertTrue(torch.equal(*rng_states))
                    self.assertEqual(list(reference.state_dict()), list(actual.state_dict()))
                    for name, value in reference.state_dict().items():
                        self.assertTrue(torch.equal(value, actual.state_dict()[name]), name)
                    self.assertIs(actual.readout.weight, actual.token_embedding.weight)
                    self.assertTrue(all(isinstance(layer.attention, LSEAttention) for layer in actual.layers))
                    # Exercise learned, non-uniform sinks rather than initialization alone.
                    with torch.no_grad():
                        for a, b in zip(reference.layers, actual.layers):
                            a.attention.sink_logit.uniform_(-2, 2)
                            b.attention.sink_logit.copy_(a.attention.sink_logit)
                    tokens = torch.randint(0, 128, (2, 18))
                    losses = [m(tokens[:, :-1], tokens[:, 1:])["loss"] for m in models]
                    for loss in losses:
                        loss.backward()
                    torch.testing.assert_close(losses[0], losses[1], atol=2e-6, rtol=2e-6)
                    for name, expected in reference.named_parameters():
                        observed = dict(actual.named_parameters())[name]
                        torch.testing.assert_close(expected.grad, observed.grad, atol=2e-6, rtol=2e-4, msg=name)
                    self.assertTrue(all(layer.attention.sink_logit.grad.abs().sum() > 0 for layer in actual.layers))

    def test_production_lse_backend_selects_lse_attention(self):
        family = WidthFamily(vocab_size=128, n_layers=4)
        model = TrainingDecoderLM(family.shape(384), attention_backend="flex-lse")
        self.assertTrue(all(isinstance(layer.attention, LSEAttention) for layer in model.layers))
        self.assertTrue(all(layer.attention.backend == "flex" for layer in model.layers))

    def test_model_check_exercises_selected_lse_backend(self):
        from training.check_model import check_model

        result = check_model(
            device="cpu", precision="fp32", sequence_length=17, local_window=8,
            attention_backend="flex-lse",
        )
        self.assertEqual(result["result"], "PASS")
        self.assertEqual(result["attention_backend"], "flex-lse")

    def test_flex_sink_forward_and_all_input_gradients(self):
        for window in [None, 8]:
            with self.subTest(window=window):
                torch.manual_seed(4)
                values = [
                    torch.randn(1, 3, 17, 16, requires_grad=True),
                    torch.randn(1, 1, 17, 16, requires_grad=True),
                    torch.randn(1, 1, 17, 16, requires_grad=True),
                    torch.randn(3, requires_grad=True),
                ]
                q, k, v, sink = values
                scores = q @ k.repeat_interleave(3, dim=1).transpose(-2, -1) / 4
                positions = torch.arange(17)
                mask = positions[None, :] <= positions[:, None]
                if window is not None:
                    mask &= positions[None, :] > positions[:, None] - window
                scores = scores.masked_fill(~mask, -float("inf"))
                sink_scores = sink.view(1, 3, 1, 1).expand(1, 3, 17, 1)
                probabilities = torch.cat((scores, sink_scores), -1).softmax(-1)[..., :-1]
                expected = probabilities @ v.repeat_interleave(3, dim=1)
                actual = sink_attention(q, k, v, sink, scale=0.25, window=window, backend="flex-test")
                torch.testing.assert_close(actual, expected, atol=2e-6, rtol=2e-5)
                weights = torch.randn_like(actual)
                expected_grads = torch.autograd.grad((expected * weights).sum(), values, retain_graph=True)
                actual_grads = torch.autograd.grad((actual * weights).sum(), values)
                for a, b in zip(actual_grads, expected_grads):
                    torch.testing.assert_close(a, b, atol=3e-6, rtol=3e-5)
                self.assertGreater(float(actual_grads[-1].abs().sum()), 0)

    def test_chunk_loss_and_checkpointing_match_reference_gradients(self):
        family = WidthFamily(
            vocab_size=128, n_layers=4, head_dim=32, max_seq_len=32, local_window=8,
            base_width=96, delta_width=192, proxy_widths=(96, 192), target_width=192,
            dropout=0.1,
        )
        with TemporaryDirectory() as temporary:
            base = write_base_shapes(family, Path(temporary) / "base.bsh")
            shape = family.shape(192, output_mult=0.05)
            torch.manual_seed(42)
            reference = set_base_shapes(MuPDecoderLM(shape), str(base))
            torch.manual_seed(42)
            training = set_base_shapes(TrainingDecoderLM(
                shape, attention_backend="reference", activation_checkpointing=True, loss_chunk_tokens=7,
            ), str(base))
            self.assertEqual(set(reference.state_dict()), set(training.state_dict()))
            for name, value in reference.state_dict().items():
                self.assertTrue(torch.equal(value, training.state_dict()[name]), name)
            self.assertIs(training.readout.weight, training.token_embedding.weight)
            self.assertEqual(training.readout.width_mult(), 2)
            inputs = torch.randint(0, 128, (2, 17))
            labels = torch.randint(0, 128, (2, 17))
            labels[0, :3] = -100
            torch.manual_seed(73)
            expected = reference(inputs, labels)["loss"]
            expected.backward()
            torch.manual_seed(73)
            actual = training(inputs, labels)["loss"]
            actual.backward()
            torch.testing.assert_close(actual, expected, atol=2e-6, rtol=2e-6)
            for name, param in reference.named_parameters():
                observed = dict(training.named_parameters())[name]
                torch.testing.assert_close(observed.grad, param.grad, atol=2e-6, rtol=2e-4, msg=name)

    @unittest.skipUnless(torch.cuda.is_available(), "compiled CUDA kernel requires a GPU")
    def test_cuda_real_window_boundary_and_sink_gradients(self):
        from training.check_model import check_model

        result = check_model(sequence_length=2065, local_window=2048)
        self.assertEqual(result["result"], "PASS")


if __name__ == "__main__":
    unittest.main()
