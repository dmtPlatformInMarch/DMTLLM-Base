"""One resident model, serialized inference, and a small local web interface."""

from __future__ import annotations

from pathlib import Path
import threading
import time
from urllib.parse import urlsplit

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse
from pydantic import BaseModel, ConfigDict, Field
from starlette.middleware.trustedhost import TrustedHostMiddleware


STATIC = Path(__file__).with_name("static")


class GenerateRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)
    prompt: str = Field(min_length=1, max_length=65536)
    max_new_tokens: int = Field(default=128, ge=1, le=4096)
    sample: bool = True
    temperature: float = Field(default=0.8, gt=0, le=5)
    top_p: float = Field(default=0.95, gt=0, le=1)
    top_k: int = Field(default=64, ge=0, le=1000000)
    repetition_penalty: float = Field(default=1.0, gt=0, le=5)
    seed: int | None = Field(default=None, ge=0, le=2**63 - 1)


class ModelRuntime:
    def __init__(self, directory, *, device="cuda", precision="auto", attention_backend=None,
                 max_new_tokens=512):
        from tokenizers import Tokenizer
        from training.generation import load_generation_export

        self.model, self.meta = load_generation_export(directory, device=device, precision=precision,
                                                       attention_backend=attention_backend)
        self.tokenizer = Tokenizer.from_file(str(Path(directory) / "tokenizer.json"))
        self.max_new_tokens = max_new_tokens
        parameter = next(self.model.parameters())
        self.device = parameter.device
        self.info = {"name": Path(directory).resolve().name, "stage": self.meta["stage"],
                     "step": self.meta["step"], "context_length": self.model.config.max_seq_len,
                     "device": str(self.device), "precision": str(parameter.dtype).removeprefix("torch."),
                     "max_new_tokens": max_new_tokens, "attention_backend": attention_backend or (
                         self.meta["attention_backend"] if self.device.type == "cuda" else "reference"),
                     "parameter_bytes": sum(p.numel() * p.element_size() for p in self.model.parameters())}

    @property
    def context_length(self):
        return self.model.config.max_seq_len

    def generate(self, ids, options):
        from training.generation import generate

        return generate(self.model, ids, eot_id=self.meta["tokenizer"]["end_of_text_id"],
                        **options.model_dump(exclude={"prompt"}))

    def run(self, options):
        import torch

        ids = self.tokenizer.encode(options.prompt, add_special_tokens=False).ids
        if not ids:
            raise ValueError("프롬프트에 토큰이 없습니다.")
        if options.max_new_tokens > self.max_new_tokens:
            raise ValueError(f"서버의 최대 생성 길이는 {self.max_new_tokens} tokens입니다.")
        if len(ids) + options.max_new_tokens > self.context_length:
            raise ValueError("프롬프트와 생성 길이의 합이 모델 context 길이를 초과합니다.")
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
            torch.cuda.reset_peak_memory_stats(self.device)
        started = time.perf_counter()
        try:
            output = self.generate(ids, options)
        except torch.OutOfMemoryError:
            # Release temporary buffers before allowing the next request.
            raise HTTPException(507, "GPU 메모리가 부족합니다. 생성 길이를 줄여 다시 시도하세요.") from None
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        elapsed = time.perf_counter() - started
        generated = output[len(ids):]
        result = {"text": self.tokenizer.decode(generated), "full_text": self.tokenizer.decode(output),
                  "prompt_tokens": len(ids), "generated_tokens": len(generated), "seconds": elapsed,
                  "tokens_per_second": len(generated) / elapsed, "settings": options.model_dump(exclude={"prompt"})}
        if self.device.type == "cuda":
            result["memory"] = {"allocated_bytes": torch.cuda.memory_allocated(self.device),
                                "reserved_bytes": torch.cuda.memory_reserved(self.device),
                                "peak_allocated_bytes": torch.cuda.max_memory_allocated(self.device)}
        return result


class TransformersRuntime(ModelRuntime):
    def __init__(self, model, *, revision, trust_remote_code, device, precision, max_new_tokens):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
        from hf_export.loading import loading_options

        options = loading_options(model, revision, trust_remote_code)
        dtype = {"auto": "auto", "bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}
        self.tokenizer = AutoTokenizer.from_pretrained(model, fix_mistral_regex=False, **options).backend_tokenizer
        self.model = AutoModelForCausalLM.from_pretrained(
            model, dtype=dtype[precision], device_map={"": device}, **options).eval()
        self.device = self.model.device
        self.max_new_tokens = max_new_tokens
        self.info = dict(name=Path(model).name, stage=Path(model).name, step=None,
                         revision=revision, context_length=self.context_length, device=str(self.device),
                         precision=str(self.model.dtype).removeprefix("torch."), max_new_tokens=max_new_tokens,
                         attention_backend="transformers",
                         parameter_bytes=sum(p.numel() * p.element_size() for p in self.model.parameters()))

    @property
    def context_length(self):
        return self.model.config.max_position_embeddings

    def generate(self, ids, options):
        import torch

        inputs = torch.tensor([ids], device=self.device)
        kwargs = {}
        if options.sample:
            kwargs.update(temperature=options.temperature, top_p=options.top_p, top_k=options.top_k)
        seeded = options.sample and options.seed is not None
        devices = [self.device] if self.device.type == "cuda" else []
        with torch.inference_mode(), torch.random.fork_rng(devices=devices, enabled=seeded):
            if seeded:
                torch.random.default_generator.manual_seed(options.seed)
                if devices:
                    with torch.cuda.device(self.device):
                        torch.cuda.manual_seed(options.seed)
            output = self.model.generate(input_ids=inputs, attention_mask=torch.ones_like(inputs),
                                         max_new_tokens=options.max_new_tokens, do_sample=options.sample,
                                         repetition_penalty=options.repetition_penalty, **kwargs)
        return output[0].tolist()


def create_app(runtime, *, allowed_hosts=()):
    app = FastAPI(title="DMTLLM Generation Demo", docs_url=None, redoc_url=None, openapi_url=None)
    app.add_middleware(TrustedHostMiddleware, allowed_hosts=["localhost", "127.0.0.1", "[::1]", *allowed_hosts])
    lock = threading.Lock()

    @app.middleware("http")
    async def headers(request: Request, call_next):
        if request.method == "POST":
            origin = request.headers.get("origin")
            if origin and urlsplit(origin).netloc != request.headers.get("host"):
                from fastapi.responses import JSONResponse
                return JSONResponse({"detail": "다른 출처의 생성 요청은 허용하지 않습니다."}, status_code=403)
        response = await call_next(request)
        response.headers.update({"Cache-Control": "no-store", "X-Content-Type-Options": "nosniff",
                                 "Content-Security-Policy": "default-src 'self'; script-src 'self'; style-src 'self'; frame-ancestors 'none'; base-uri 'none'"})
        return response

    @app.get("/")
    def index():
        return FileResponse(STATIC / "index.html")

    @app.get("/app.js")
    def javascript():
        return FileResponse(STATIC / "app.js", media_type="text/javascript")

    @app.get("/style.css")
    def stylesheet():
        return FileResponse(STATIC / "style.css", media_type="text/css")

    @app.get("/api/model")
    def model():
        return runtime.info

    @app.post("/api/generate")
    def generate(options: GenerateRequest):
        if not lock.acquire(blocking=False):
            raise HTTPException(409, "다른 요청을 생성 중입니다. 완료 후 다시 시도하세요.")
        try:
            return runtime.run(options)
        except ValueError as error:
            raise HTTPException(422, str(error)) from None
        finally:
            lock.release()

    return app
