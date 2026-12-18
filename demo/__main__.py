"""python -m demo --model /path/to/yarn-stage-export"""

import argparse
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--hf-model", help="Transformers directory or Hub model ID")
    parser.add_argument("--revision", help="Reviewed Hub commit SHA")
    parser.add_argument("--trust-remote-code", action="store_true")
    source.add_argument("--model", type=Path, help="YaRN stage export directory")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--precision", choices=("auto", "bf16", "fp16", "fp32"), default="auto")
    parser.add_argument("--attention-backend", choices=("reference", "flex", "flex-lse"))
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--allow-host", action="append", default=[])
    parser.add_argument("--max-new-tokens", type=int, default=512)
    args = parser.parse_args()
    if not 1 <= args.port <= 65535 or not 1 <= args.max_new_tokens <= 4096:
        parser.error("port must be 1..65535 and max-new-tokens must be 1..4096")
    from .server import ModelRuntime, create_app
    import uvicorn
    kwargs = dict(device=args.device, precision=args.precision, max_new_tokens=args.max_new_tokens)
    if args.hf_model:
        from .server import TransformersRuntime
        if args.attention_backend:
            parser.error("--attention-backend requires --model")
        runtime = TransformersRuntime(args.hf_model, revision=args.revision,
                                      trust_remote_code=args.trust_remote_code, **kwargs)
    else:
        if args.revision or args.trust_remote_code:
            parser.error("--revision and --trust-remote-code require --hf-model")
        runtime = ModelRuntime(args.model, attention_backend=args.attention_backend, **kwargs)
    print(f"Demo ready: http://{args.host}:{args.port}", flush=True)
    allowed_hosts = args.allow_host or (["*"] if args.host in {"0.0.0.0", "::"} else [args.host])
    uvicorn.run(create_app(runtime, allowed_hosts=allowed_hosts),
                host=args.host, port=args.port, workers=1)


if __name__ == "__main__":
    main()
