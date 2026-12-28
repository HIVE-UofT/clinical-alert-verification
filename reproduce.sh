#!/usr/bin/env bash
# The release stays intact. Experimental outputs go in a fresh working directory.
set -euo pipefail
cd "$(dirname "$0")"
root="$PWD"
mode=${1:-verify}
workers=${WORKERS:-2}
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1
draw_figures() {
  Rscript figures/Figure_1.R
  Rscript figures/Figure_2.R
}
if [[ "$mode" == figures ]]; then
  draw_figures
  exit
fi
case "$mode" in
  verify|cart|all) ;;
  *) echo "Usage: bash reproduce.sh [verify|figures|cart|all]" >&2; exit 2 ;;
esac
python -c 'import sys; sys.exit(0 if __debug__ else "Run with Python assertions enabled.")'
if [[ "$mode" == verify ]]; then
  python verify.py
  exit
fi
[[ "$workers" =~ ^[1-8]$ ]] || { echo "Use WORKERS=1 to 8." >&2; exit 2; }
command -v java >/dev/null
if [[ "$mode" == all ]]; then
  command -v "${CXX:-g++}" >/dev/null
  command -v Rscript >/dev/null
fi
python - <<'PY'
from importlib.metadata import version
from pathlib import Path
for line in Path('ensembles/requirements.txt').read_text().splitlines():
    name, expected = line.split('==')
    if version(name) != expected:
        raise SystemExit(f"Install {name}=={expected} in the project environment.")
PY
mkdir -p runs
stage=$(mktemp -d "$root/runs/${mode}.XXXXXXXX")
echo "Working directory $stage"
python - "$stage" <<'PY'
import shutil,sys
from pathlib import Path
dest=Path(sys.argv[1])
# Copy code and reference inputs only. A run must create every result it uses.
for directory in ("single_trees", "ensembles", "figures", "replay"):
    skip = ["cache", "data", "results", "__pycache__", "*.pyc", "predictions.zip"]
    if directory == "replay":
        skip.extend(["decisions.zip", "scores.zip"])
    if directory == "figures":
        skip.extend(["*.csv", "*.pdf"])
    shutil.copytree(directory, dest/directory, ignore=shutil.ignore_patterns(*skip))
PY
if [[ "$mode" == all ]]; then
  # Hummingbird and the original converter use separate ONNX dependencies.
  mkdir -p "$stage/extension/results"
  cp "${HUMMINGBIRD_SUMMARY:-$root/extension/results/summary.csv}" "$stage/extension/results/summary.csv"
fi
cd "$stage"
if [[ -n "${UCI_DATA:-}" ]]; then
  mkdir -p ensembles/data
  for name in 17.zip 45.zip 296.zip data.csv; do cp "$UCI_DATA/$name" ensembles/data/; done
fi
python ensembles/acquire.py
python ensembles/prep.py
mkdir -p single_trees/results ensembles/results
python single_trees/refit.py --workers "$workers"
python single_trees/readers.py --workers "$workers"
python single_trees/complete.py
python single_trees/probes.py
python single_trees/splits.py
python single_trees/evaluate.py --workers "$workers"
python single_trees/service.py
python single_trees/summarize.py
python single_trees/audit.py
python single_trees/selection_check.py
python single_trees/trace_alerts.py
python single_trees/service.py --check
python ensembles/ensemble_cart.py --prior "$stage"
if [[ "$mode" == all ]]; then
  PREPARED=1 WORKERS="$workers" bash ensembles/reproduce.sh
  python figures/trace_case.py --root "$stage/ensembles"
  python figures/onnx_paths.py --root "$stage/ensembles"
  python figures/Figure_data.py
  bash replay/run.sh
  python figures/check_figures.py
  draw_figures
fi
echo "Completed $mode in $stage"
