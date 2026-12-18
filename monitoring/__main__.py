"""Run from the project root with `python -m monitoring`."""

import argparse
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description="Read-only DMTLLM training dashboard (no Torch or W&B API)")
    parser.add_argument("--run-dir", action="append", help="Limit active-trainer detection to this directory; repeat to widen the scope")
    parser.add_argument("--runs-root", default=str(Path(__file__).resolve().parents[1] / "training" / "runs"),
                        help="Automatically follow the active trainer below this root (ignored with --run-dir)")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=6006)
    parser.add_argument("--allow-host", action="append", default=[], help="Additional exact HTTP Host name for a trusted proxy")
    parser.add_argument("--demo", action="store_true", help="Use clearly labeled example logs in a temporary directory")
    args = parser.parse_args()
    if args.demo and args.run_dir:
        parser.error("--demo and --run-dir cannot be combined")
    if not 1 <= args.port <= 65535:
        parser.error("--port must be between 1 and 65535")
    import uvicorn
    from .logs import RunStore
    from .server import create_app
    demo = None
    if args.demo:
        from .demo import create_demo
        demo = create_demo()
        store = RunStore(run_dirs=[Path(demo.name) / "exp21_demo"], demo=True)
    else:
        store = RunStore(args.runs_root, args.run_dir or ())
    print(f"DMTLLM monitor: http://{args.host}:{args.port}  (read-only; no trainer imports)", flush=True)
    try:
        uvicorn.run(create_app(store, allowed_hosts=[*args.allow_host, args.host]), host=args.host, port=args.port)
    finally:
        if demo:
            demo.cleanup()


if __name__ == "__main__":
    main()
