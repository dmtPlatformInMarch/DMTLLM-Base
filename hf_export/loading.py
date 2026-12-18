"""Shared policy for local Transformers folders and reviewed Hub snapshots."""

import re
from pathlib import Path


def loading_options(model, revision, trust_remote_code):
    options = {"trust_remote_code": trust_remote_code}
    if Path(model).is_dir():
        if revision:
            raise ValueError("Use --revision only with a Hub model ID")
    elif revision or trust_remote_code:
        if not re.fullmatch("[0-9a-f]{40}", revision or ""):
            raise ValueError("Provide a reviewed 40-character Hub commit with --revision")
        options["revision"] = revision
    return options
