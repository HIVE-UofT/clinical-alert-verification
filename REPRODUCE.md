# Reproducing the results

## Redraw the figures

From the repository root, run `bash reproduce.sh` with R and Cairo graphics installed. This writes `figures/Figure1.pdf` and `figures/Figure2.pdf` from the included CSV files. No patient records or Python environment are needed.

The public plot uses crossing counts grouped at three decimal places with direction preserved. Two illustrative score paths are rounded to four places. Full runs draw the figures from locally generated scores. Rounding is used for display only.

## Rebuild the experiments

Read [the data sources and terms](DATA_SOURCES.md) first. The full run downloads four UCI files and checks each SHA-256 digest. To use local copies instead, set UCI_DATA to the absolute path of the directory containing 17.zip, 45.zip, 296.zip and data.csv. Each run creates a new working directory under runs/. Keep this directory private. Allow several GB of free space.

The reference environment used Linux x86-64, OpenJDK 21, g++ with C++17, Python 3.12 and R 4.5 with Cairo. The local scoring tests use loopback networking.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
WORKERS=2 bash reproduce.sh all
```

For single trees alone use `bash reproduce.sh cart`. The counts are saved in `replay/cache/cart/cart_counts.csv` inside the run directory. Each of the 240 single trees is scored at eight input settings on its original test partition. The full run also evaluates the ensembles and additional scoring programs. It uses the released Hummingbird summary for Figure 2 unless HUMMINGBIRD_SUMMARY points to a newly generated summary.csv. Timings depend on hardware and system load.

Hummingbird uses a separate Python environment as the converters require different ONNX versions. The next commands run the CPU experiment and save the results under `runs/`.

```bash
deactivate
python3.12 -m venv .venv-torch
source .venv-torch/bin/activate
python -m pip install -r hummingbird/requirements.txt
WORKERS=2 bash hummingbird/run.sh
```

For the additional comparison with ONNX, export BASE_RUN as the absolute path printed by the completed all run before starting hummingbird/run.sh. Then run `python hummingbird/decomposition.py` to partition the earlier alert changes. Load only locally fitted models from a trusted run.

## Interpreting the tables

The main comparisons are in `replay/results/` and `hummingbird/results/`. The full run writes the intermediate results to its working directory. [Zenodo](https://doi.org/10.5281/zenodo.25701146) provides the original release and its additional tables.

In replay/results/summary.csv and hummingbird/results/summary.csv, D counts alert changes across repeated test partitions. Columns ending in P count affected comparisons with a detection probability of at least 0.95. Columns ending in E sum the expected number of changes found. Divide this sum by D to estimate recovery when D is positive. Source denotes input replay.

The protocol files describe the comparisons.
