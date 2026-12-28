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
python hummingbird/refit.py --root "$work" --workers "${WORKERS:-2}"
python hummingbird/transfer.py --root "$work" --out "$work" --workers "${WORKERS:-2}"
python hummingbird/analyse.py --root "$work"
python hummingbird/batch_scoring.py --root "$work" --out "$work" --workers 2
python hummingbird/call_summary.py "$work"
if [[ -n "${BASE_RUN:-}" ]]; then
  python hummingbird/controls.py --root "$work"
fi
