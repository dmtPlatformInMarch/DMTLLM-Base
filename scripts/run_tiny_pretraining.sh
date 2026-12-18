#!/usr/bin/env bash
# Exercise the real prepare/train/resume CLI with the test suite's synthetic corpus.
set -euo pipefail
cd "$(dirname "$0")/.."
export OMP_NUM_THREADS=1
RUN=$(mktemp -d)
export RUN
echo "Synthetic run directory: $RUN"
PYTHONPATH=tests python - <<'PY'
import os
from pathlib import Path
from test_final_pretraining import fixture
from test_yarn_continuation import yarn_config
from training.long_document_audit import write_json

root = Path(os.environ["RUN"]).resolve()
config = fixture(root)
write_json(root / "prepare.json", config.to_dict())
write_json(root / "train.json", yarn_config(config, root).to_dict())

PY
echo "Preparing synthetic data"
python -m training.final_main --config "$RUN/prepare.json" prepare
echo "Stopping after the first update"
python -m training.yarn_main --config "$RUN/train.json" train --device cuda --max-steps 1
echo "Resuming from the saved checkpoint"
python -m training.yarn_main --config "$RUN/train.json" train --device cuda --resume
python - <<'PY'
import json
import os
from pathlib import Path

run = Path(os.environ["RUN"]) / "yarn-run"
state = json.loads((run / "state.json").read_text())
if (state["status"], state["step"], state["tokens_seen"]) != ("complete", 8, 2048):
    raise SystemExit(f"Unexpected final state in {run}/state.json")
print(f"Training complete: 8 updates, 2048 targets. Results: {run}")
PY
