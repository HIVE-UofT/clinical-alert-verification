#!/usr/bin/env bash
# Start with a fresh copy of this directory and the pinned Python environment.
# Python 3.12, OpenJDK 21 on PATH and g++ with C++17 were used.
set -eu
cd "$(dirname "$0")"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python - <<'PY'
from importlib.metadata import version
from pathlib import Path
for line in Path("requirements.txt").read_text().splitlines():
    name, number = line.strip().split("==")
    if version(name) != number:
        raise SystemExit(f"Use {name}=={number} in a clean environment.")
PY
if [[ "${PREPARED:-0}" != 1 ]]; then
  python acquire.py
  python prep.py
fi
python ensemble_trace.py
python ensemble_fit.py --workers "${WORKERS:-3}"
python trace_inputs.py
python ensemble_eval.py
python ensemble_isolate.py
python ensemble_case.py
python ensemble_overlap.py
python ensemble_overlap.py --check
python ensemble_splits.py
python ensemble_service.py
python ensemble_service.py --check
python ensemble_check.py
python ensemble_summarise.py
python ensemble_paired.py
python ensemble_misses.py
python audit_tables.py --build
