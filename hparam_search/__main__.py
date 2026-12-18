from __future__ import annotations

if __package__:
    from .cli import main
else:
    # Support ``python hparam_search/__main__.py`` from the repository root.
    # Package execution with ``python -m hparam_search`` remains preferred.
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from hparam_search.cli import main


if __name__ == "__main__":
    raise SystemExit(main())
