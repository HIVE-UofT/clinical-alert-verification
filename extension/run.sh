#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1
mkdir -p runs
work=$(mktemp -d "$PWD/runs/hummingbird.XXXXXXXX")
echo "Run folder $work"
cp ensembles/{acquire.py,prep.py,reference_hashes.csv} "$work"
if [[ -n "${UCI_DATA:-}" ]]; then
  mkdir "$work/data"
  cp "$UCI_DATA"/{17.zip,45.zip,296.zip,data.csv} "$work/data/"
fi
python "$work/acquire.py"
python "$work/prep.py"
python extension/refit.py --root "$work" --workers "${WORKERS:-2}"
python extension/transfer.py --root "$work" --out "$work" --workers "${WORKERS:-2}"
python extension/analyse.py --root "$work"
python extension/batch_check.py --root "$work" --out "$work" --workers 2
python extension/call_summary.py "$work"
if [[ -n "${BASE_RUN:-}" ]]; then
  python extension/controls.py --root "$work" --check
fi
python - "$work" <<'PY'
import pandas as pd
from pathlib import Path
import sys
ref = Path("extension/results")
observed = Path(sys.argv[1]) / "results"
for name in ("native_hashes.csv", "manifest.csv", "comparisons.csv.gz", "summary.csv", "call_summary.csv"):
    a = pd.read_csv(observed/name, float_precision="round_trip")
    b = pd.read_csv(ref/name, float_precision="round_trip")
    pd.testing.assert_frame_equal(a,b,check_dtype=False,rtol=1e-12,atol=1e-13)
    print("Matched",name)
PY
