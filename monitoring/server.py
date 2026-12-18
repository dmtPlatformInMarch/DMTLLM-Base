"""Local read-only HTTP API and self-contained dashboard assets."""

from pathlib import Path

from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import FileResponse
from starlette.middleware.trustedhost import TrustedHostMiddleware

from .logs import RunStore


STATIC = Path(__file__).with_name("static")


def create_app(store=None, *, allowed_hosts=()):
    store = store or RunStore(Path(__file__).resolve().parents[1] / "training" / "runs")
    app = FastAPI(title="DMTLLM Training Monitor", docs_url=None, redoc_url=None, openapi_url=None)
    app.add_middleware(TrustedHostMiddleware, allowed_hosts=["127.0.0.1", "localhost", "[::1]", *allowed_hosts])

    @app.middleware("http")
    async def headers(request, call_next):
        response = await call_next(request)
        response.headers.update({"Cache-Control": "no-store", "X-Content-Type-Options": "nosniff",
                                 "Referrer-Policy": "no-referrer",
                                 "Content-Security-Policy": "default-src 'self'; script-src 'self'; style-src 'self' 'unsafe-inline'; img-src 'self' data:; connect-src 'self'; frame-ancestors 'none'; base-uri 'none'; form-action 'none'"})
        return response

    def run_for(key):
        try:
            return store.get(key)
        except KeyError:
            raise HTTPException(404, "Unknown run") from None

    @app.get("/api/runs")
    def runs():
        return store.listing()

    @app.get("/api/runs/{key}")
    def snapshot(key: str):
        run = run_for(key)
        with run.lock:
            try:
                return {**run.snapshot(), "demo": store.demo, "process_active": not store.demo}
            except (OSError, ValueError):
                raise HTTPException(503, "Run logs are not readable; check the configured directory permissions") from None

    @app.get("/api/runs/{key}/series")
    def series(key: str, metric: str = Query("loss", max_length=80),
               subset: str = Query("train", pattern="^(train|validation)$"),
               group: str | None = Query(None, max_length=128), stage: str | None = Query(None, max_length=128),
               context: int = Query(4096, ge=1, le=1048576), axis: str = Query("step", pattern="^(step|tokens)$"),
               start: float | None = Query(None, ge=0, allow_inf_nan=False),
               end: float | None = Query(None, ge=0, allow_inf_nan=False),
               limit: int = Query(1200, ge=16, le=5000), smooth: int = Query(0, ge=0, le=200)):
        if start is not None and end is not None and start > end:
            raise HTTPException(422, "start must not exceed end")
        run = run_for(key)
        with run.lock:
            return run.series(metric=metric, subset=subset, group=group, stage=stage, context=context,
                              axis=axis, start=start, end=end, limit=limit, smooth=smooth)

    @app.get("/api/runs/{key}/groups")
    def groups(key: str, context: int = Query(4096, ge=1, le=1048576), stage: str | None = Query(None, max_length=128)):
        run = run_for(key)
        with run.lock:
            return {"groups": run.group_table(context=context, stage=stage)}

    @app.get("/")
    def index():
        return FileResponse(STATIC / "index.html")

    @app.get("/docs", include_in_schema=False)
    def project_docs():
        return FileResponse(STATIC / "docs.html")

    @app.get("/docs.css")
    def docs_css():
        return FileResponse(STATIC / "docs.css", media_type="text/css")

    @app.get("/model-architecture.svg")
    def architecture():
        return FileResponse(STATIC / "model-architecture.svg", media_type="image/svg+xml")

    @app.get("/sink-attention.svg")
    def sink_diagram():
        return FileResponse(STATIC / "sink-attention.svg", media_type="image/svg+xml")

    @app.get("/app.js")
    def javascript():
        return FileResponse(STATIC / "app.js", media_type="text/javascript")

    @app.get("/style.css")
    def css():
        return FileResponse(STATIC / "style.css", media_type="text/css")

    return app
