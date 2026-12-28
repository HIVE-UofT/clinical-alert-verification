#!/usr/bin/env bash
# Invoke after the model fitting and scoring scripts in a fresh run directory.
set -euo pipefail
cd "$(dirname "$0")/.."
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
workers=${WORKERS:-2}
sha256sum -c replay/selection.sha256
mkdir -p replay/results
python replay/numerical_replay.py
python replay/cart.py
python replay/treelite_run.py --out replay/cache/treelite
python replay/jpmml_run.py --workers "$workers"
for reader in jpmml treelite;do
  cp "replay/cache/$reader/manifest.csv" "replay/results/${reader}_manifest.csv"
done
python replay/prepare.py --root ensembles --out replay/cache/work --treelite replay/cache/treelite --workers "$workers"
python replay/evidence.py
python replay/scores.py --pack
python replay/residuals.py
python replay/evaluate.py --workers "$workers"
python replay/check.py
python replay/pairs.py
python replay/ordering.py
python replay/timing.py
python figures/replay_data.py
