"""Offline tests. Candidate strings are never executed."""

import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import Mock, patch

try:
    import torch
    import mup
    from evaluation import coding
    from evaluation.kv_cache import KVCache
    from hparam_search.config import ModelShape
    from model.decoder import TrainingDecoderLM
    from model.position import set_position_scale
    from model.yarn import YarnRotaryEmbedding
    from training.main_export import last_token_logits
except ImportError as error:
    raise unittest.SkipTest(str(error))


class EvaluationTests(unittest.TestCase):
    @torch.inference_mode()
    def test_cached_logits_match_reference(self):
        config = ModelShape(vocab_size=64, n_layers=2, d_model=32, head_dim=8, n_heads=4,
                            n_kv_heads=2, d_ff=256, max_seq_len=32, local_window=4,
                            rope_theta=10000, rms_norm_eps=1e-5, dropout=0,
                            attention_pattern=("local", "global"), zero_query=False)
        model = TrainingDecoderLM(config, attention_backend="reference").eval()
        mup.set_base_shapes(model, None)
        for layer in model.layers:
            layer.attention.sink_logit.copy_(torch.linspace(-2, 2, 4))
        tokens = torch.randint(0, 64, (1, 18))
        for mode in ("base", "pi", "yarn"):
            if mode == "pi":
                set_position_scale(model, 2)
            if mode == "yarn":
                for layer in model.layers:
                    layer.attention.rope = YarnRotaryEmbedding(
                        dim=8, theta=10000, original_context_length=8, factor=4)
            cache = KVCache(model, 18)
            for start, end in [(0, 11), (11, 12), (12, 17), (17, 18)]:
                cached = cache.logits(tokens[:, start:end], chunk_size=3)
                torch.testing.assert_close(cached, last_token_logits(model, tokens[:, :end]),
                                           atol=1e-5, rtol=1e-5)
            with self.assertRaises(ValueError):
                cache.logits(tokens[:, :1])

    @patch("evaluation.coding.prompts", return_value=[("HumanEval/0", "a\n"), ("HumanEval/1", "b\n")])
    def test_code_resume(self, _):
        with TemporaryDirectory() as directory:
            args = SimpleNamespace(output_dir=Path(directory), code_cache=None, limit=1, code_max_tokens=10)
            model = Mock(max_length=100)
            model.tok_encode.return_value = [1]
            model.generate_until.return_value = ["    return 1"]
            first = coding.generate_code(model, "humaneval", args, {})
            self.assertFalse(first["complete"])
            args.limit = None
            last = coding.generate_code(model, "humaneval", args, {})
            self.assertTrue(last["complete"])
            self.assertEqual(model.generate_until.call_count, 2)
            rows = list(map(json.loads, Path(last["samples"]).read_text().splitlines()))
            self.assertEqual(rows[1], {"task_id": "HumanEval/1", "solution": "b\n    return 1"})
            with self.assertRaises(ValueError):
                coding.generate_code(model, "humaneval", args, {"step": 2})

    def test_scorer_requires_complete_distinct_ids(self):
        from evaluation.code_eval import validate_samples

        with TemporaryDirectory() as directory:
            path = Path(directory) / "humaneval.jsonl"
            rows = [json.dumps({"task_id": f"HumanEval/{i}", "solution": "pass"}) for i in range(164)]
            path.write_text("\n".join(rows))
            validate_samples("humaneval", path)
            rows[-1] = rows[0]
            path.write_text("\n".join(rows))
            with self.assertRaises(ValueError):
                validate_samples("humaneval", path)

    def test_two_math_filters_count_one_question(self):
        try:
            from evaluation.belebele import summarize
        except ImportError as error:
            self.skipTest(str(error))
        run = {"results": {"gsm8k": {"exact_match,strict-match": 0., "exact_match,flexible-extract": 1.}},
               "versions": {"gsm8k": 3}, "samples": {"gsm8k": [{"doc_id": 0}, {"doc_id": 0}]}}
        result = summarize("gsm8k", run)
        self.assertEqual(result["questions"], 1)
        self.assertEqual(result["exact_match"], {"strict-match": 0., "flexible-extract": 1.})

    def test_mixed_shots_and_explicit_zero(self):
        try:
            from evaluation import belebele as cli
        except ImportError as error:
            self.skipTest(str(error))

        model = SimpleNamespace(device="cpu", model=torch.nn.Linear(1, 1))
        with (TemporaryDirectory() as directory,
              patch.object(cli, "load_model", return_value=(model, {})) as load,
              patch.object(cli, "TaskManager"),
              patch.object(cli, "evaluate_task", return_value={"accuracy": 0., "exact_match": {}}) as evaluate,
              patch.object(cli.coding, "generate_code", return_value={}) as code,
              patch.object(cli.ruler, "evaluate_ruler") as ruler,
              patch("builtins.print")):
            path = Path(directory) / "report.json"
            argv = ["evaluation", "--output", str(path), "--tasks", "all"]
            with patch("sys.argv", argv):
                cli.main()
            load.assert_called_once()
            self.assertEqual([call.args[1] for call in code.call_args_list], ["humaneval", "mbpp"])
            ruler.assert_called_once()
            report = json.loads(path.read_text())
            self.assertNotIn("num_fewshot", report)
            self.assertEqual(len(report["num_fewshot_by_task"]), 15)
            actual = {call.args[2]: call.args[-1] for call in evaluate.call_args_list}
            self.assertEqual(actual, {
                "piqa": 0, "arc_easy": 0, "arc_challenge": 0, "hellaswag": 0, "winogrande": 0,
                "mmlu": 5, "kmmlu": 5, "haerae": 5, "belebele_kor_Hang": 5, "global_mmlu_full_ko": 5,
                "gsm8k": 8, "mgsm_native_cot_en": 8,
            })
            evaluate.reset_mock()
            with patch("sys.argv", argv[:-1] + ["belebele", "gsm8k", "belebele", "--num-fewshot", "0"]):
                cli.main()
            self.assertEqual([call.args[-1] for call in evaluate.call_args_list], [0, 0])
            report = json.loads(path.read_text())
            self.assertEqual(report["num_fewshot"], 0)
            self.assertEqual(report["num_fewshot_by_task"], {"belebele": 0, "gsm8k": 0})

    def test_resume_existing_report(self):
        try:
            from evaluation import belebele as cli
        except ImportError as error:
            self.skipTest(str(error))
        metadata = {"step": 95367, "weights_sha256": "original", "tokenizer_sha256": "tok"}
        model = SimpleNamespace(device="cpu", model=torch.nn.Linear(1, 1))
        with (TemporaryDirectory() as directory,
              patch.object(cli, "load_model", side_effect=lambda args: (model, metadata.copy())),
              patch.object(cli, "TaskManager"),
              patch.object(cli, "evaluate_task", return_value={"accuracy": 0.5}) as evaluate,
              patch("builtins.print")):
            path = Path(directory) / "report.json"
            argv = ["evaluation", "--output", str(path), "--tasks", "piqa", "belebele"]
            with patch("sys.argv", argv):
                cli.main()
            evaluate.reset_mock()
            with patch("sys.argv", argv + ["--resume", "--languages", "ko", "en"]):
                cli.main()
            evaluate.assert_called_once()
            self.assertEqual(evaluate.call_args.args[2], "belebele_eng_Latn")
            saved = path.read_bytes()
            self.assertEqual(set(json.loads(saved)["languages"]), {"ko", "en"})
            metadata["weights_sha256"] = "different"
            with patch("sys.argv", argv + ["--resume"]), self.assertRaisesRegex(ValueError, "weights_sha256"):
                cli.main()
            self.assertEqual(path.read_bytes(), saved)
            with patch.object(Path, "replace", side_effect=OSError), self.assertRaises(OSError):
                cli.save_report(path, {})
            self.assertEqual(path.read_bytes(), saved)

    def test_resume_ruler_before_hotpot(self):
        try:
            from evaluation import ruler
        except ImportError as error:
            self.skipTest(str(error))
        previous = {task: {"score": 0.25, "questions": 500} for task in ruler.SUBTASKS[:-1]}
        results = {"4096": {"subtasks": previous.copy()}}
        args = SimpleNamespace(hf_model="model", lengths=[4096], ruler_tasks=ruler.SUBTASKS, limit=None)
        model = SimpleNamespace(max_length=32768, tokenizer=Mock())
        task = "ruler_qa_hotpot"
        run = {"samples": {task: [{"doc": {"max_length": 4096}}] * 500},
               "results": {task: {"4096,none": 0.5}}}
        with (patch.object(ruler, "TaskManager"),
              patch("evaluation.hotpot.task_config", return_value={"task": task}),
              patch.object(ruler.evaluator, "simple_evaluate", return_value=run) as evaluate,
              patch("builtins.print")):
            ruler.evaluate_ruler(model, args, results, Mock())
            ruler.evaluate_ruler(model, args, results, Mock())
        evaluate.assert_called_once()
        self.assertEqual(evaluate.call_args.kwargs["tasks"][0]["task"], task)
        self.assertTrue(results["4096"]["full_suite"])
        self.assertAlmostEqual(results["4096"]["macro_score"], 3.5 / 13)
        for key, value in previous.items():
            self.assertEqual(results["4096"]["subtasks"][key], value)
