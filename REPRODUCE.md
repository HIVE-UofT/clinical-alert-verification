# Reproducing the results

## Check the results without downloading data

Use Linux and Python 3.12. The quick check needs only NumPy and pandas. The figure scripts use R with Cairo graphics. Run these commands in the repository root.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install numpy==2.3.5 pandas==2.2.3
bash reproduce.sh verify
bash reproduce.sh figures
```

The first check validates the released table digests and recalculates affected fits, detection counts and expected recoveries from fit-level results. It also checks the reported totals and the aggregate follow-up calls. The second command writes Figure1.pdf and Figure2.pdf under figures/. The public plot uses crossing counts grouped at three decimal places with direction preserved. Two illustrative score paths are rounded to four places. Full runs draw the figures from locally generated scores. Rounding is used for display only.

## Rebuild the experiments

Read [the data sources and terms](DATA_SOURCES.md) first. The full run downloads four UCI files and checks each SHA-256 digest. To use local copies instead, set UCI_DATA to the absolute path of the directory containing 17.zip, 45.zip, 296.zip and data.csv. Each run creates a new working directory under runs/. Keep this directory private. Allow several GB of free space.

The reference environment used Linux x86-64, OpenJDK 21, g++ with C++17, Python 3.12 and R 4.5 with Cairo. The local scoring tests use loopback networking. Use the environment created above.

```bash
python -m pip install -r requirements.txt
WORKERS=2 bash reproduce.sh all
```

For single trees alone use `bash reproduce.sh cart`. The scripts rebuild the arrays and fitted models from the source datasets. They check 120 test matrices and the digests of 1,920 single-tree score vectors. The full run also evaluates the ensembles and additional scoring programs. It uses the released Hummingbird summary for Figure 2 unless HUMMINGBIRD_SUMMARY points to a newly generated summary.csv. Timings depend on hardware and system load.

Hummingbird uses a separate Python environment as the converters require different ONNX versions. The next commands run the CPU implementation experiment and compare its outputs with the released tables.

```bash
deactivate
python3.12 -m venv .venv-torch
source .venv-torch/bin/activate
python -m pip install -r extension/requirements.txt
WORKERS=2 bash extension/run.sh
```

For the additional comparison with ONNX, export BASE_RUN as the absolute path printed by the completed all run before starting extension/run.sh. Then run `python extension/decomposition.py` to partition the earlier alert changes. Load only locally fitted models from a trusted run.

## Interpreting the tables

In replay/results/summary.csv and extension/results/summary.csv, D counts alert changes across repeated test partitions. Columns ending in P count affected comparisons with a detection probability of at least 0.95. Columns ending in E sum the expected number of changes found. Divide this sum by D to estimate recovery when D is positive. Source denotes input replay.

The protocol files describe the comparisons. Checksum files cover this distribution. They do not establish when an analysis was planned.
