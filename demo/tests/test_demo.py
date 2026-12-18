"""HTTP validation, inference serialization and error recovery without a GPU."""

import threading
import unittest

from fastapi.testclient import TestClient

from demo.server import GenerateRequest, ModelRuntime, create_app


class FakeRuntime:
    info = {"stage": "base4k", "context_length": 4096, "max_new_tokens": 512}

    def run(self, options):
        self.last = options
        return {"text": "생성 결과", "prompt_tokens": 2, "generated_tokens": 3}


class DemoTests(unittest.TestCase):
    def setUp(self):
        self.runtime = FakeRuntime()
        self.client = TestClient(create_app(self.runtime), base_url="http://127.0.0.1")

    def test_assets_model_and_sampling_request(self):
        for path in ("/", "/app.js", "/style.css", "/api/model"):
            with self.subTest(path=path):
                response = self.client.get(path)
                self.assertEqual(response.status_code, 200)
                self.assertEqual(response.headers["cache-control"], "no-store")
        response = self.client.post("/api/generate", json={"prompt": "안녕하세요", "sample": True,
                                    "temperature": .7, "top_p": .85, "top_k": 20,
                                    "repetition_penalty": 1.2, "seed": 123, "max_new_tokens": 32})
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["text"], "생성 결과")
        self.assertEqual(self.runtime.last.seed, 123)
        self.assertEqual(self.runtime.last.top_p, .85)

    def test_bad_parameters_and_arbitrary_model_paths_rejected(self):
        for invalid in ({"prompt": ""}, {"temperature": 0}, {"top_p": 1.1},
                        {"top_k": -1}, {"max_new_tokens": 4097}, {"seed": -1},
                        {"model": "/tmp/another-model"}):
            with self.subTest(invalid=invalid):
                response = self.client.post("/api/generate", json={"prompt": "테스트", **invalid})
                self.assertEqual(response.status_code, 422)
        self.assertEqual(self.client.get("/api/generate").status_code, 405)
        self.assertEqual(self.client.get("/export.json").status_code, 404)
        self.assertEqual(self.client.post("/api/generate", headers={"Origin": "https://other.example"},
                                         json={"prompt": "테스트"}).status_code, 403)

    def test_busy_request_rejected_and_lock_released_after_error(self):
        entered, release = threading.Event(), threading.Event()
        results = []
        def blocked(options):
            entered.set()
            release.wait(5)
            raise ValueError("context 초과")
        self.runtime.run = blocked
        worker = threading.Thread(target=lambda: results.append(self.client.post("/api/generate", json={"prompt": "첫 요청"})))
        worker.start()
        try:
            self.assertTrue(entered.wait(5))
            self.assertEqual(self.client.post("/api/generate", json={"prompt": "둘째"}).status_code, 409)
        finally:
            release.set()
            worker.join(5)
        self.assertEqual(results[0].status_code, 422)
        self.runtime.run = FakeRuntime().run
        self.assertEqual(self.client.post("/api/generate", json={"prompt": "다시"}).status_code, 200)

    def test_runtime_rejects_empty_tokens_server_limit_and_context_overflow(self):
        from types import SimpleNamespace
        runtime = ModelRuntime.__new__(ModelRuntime)
        runtime.max_new_tokens = 4
        runtime.model = SimpleNamespace(config=SimpleNamespace(max_seq_len=5))
        for ids, count in (([], 1), ([1], 5), ([1, 2], 4)):
            runtime.tokenizer = SimpleNamespace(encode=lambda *args, **kwargs: SimpleNamespace(ids=ids))
            with self.subTest(ids=ids, count=count), self.assertRaises(ValueError):
                runtime.run(GenerateRequest(prompt="테스트", max_new_tokens=count))


if __name__ == "__main__":
    unittest.main()
