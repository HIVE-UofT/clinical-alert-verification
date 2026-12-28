"""Refit the 360 native ensembles and check their scores against the original runs."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
from hashlib import sha256
import os
from pathlib import Path

for variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[variable] = "1"

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import (
    GradientBoostingClassifier,
    HistGradientBoostingClassifier,
    RandomForestClassifier,
)


def classifier(family):
    if family == "RF":
        return RandomForestClassifier(
            n_estimators=100, max_depth=10, random_state=1, n_jobs=1
        )
    if family == "GB":
        return GradientBoostingClassifier(n_estimators=100, max_depth=3, random_state=1)
    if family == "HB":
        return HistGradientBoostingClassifier(random_state=0)
    raise ValueError(f"Unknown model family {family}")


def digest(array):
    return sha256(np.ascontiguousarray(array).tobytes()).hexdigest()


def fit_one(task):
    cache, expected = task
    key = expected["key"]
    split, family = key.rsplit("_", 1)
    with np.load(cache / f"{split}.npz") as arrays:
        train, x, y = arrays["train"], arrays["X"], arrays["y"]
    if digest(x) != expected["matrix"]:
        raise ValueError(f"{key}: test matrix does not match reference")
    columns = [f"x{i}" for i in range(x.shape[1])]
    model = classifier(family)
    model.fit(pd.DataFrame(train, columns=columns), pd.Series(y, name="label"))
    if list(model.classes_) != [0, 1]:
        raise ValueError(f"{key}: unexpected class order")
    p = model.predict_proba(pd.DataFrame(x, columns=columns))[:, 1]
    native = digest(p)
    if native != expected["native"]:
        raise ValueError(f"{key}: score hash {native} does not match reference")
    dest = cache / "fitted" / key
    joblib.dump(model, dest.with_suffix(".joblib"))
    np.savez_compressed(dest.with_suffix(".npz"), native=p)
    return key, len(p), expected["matrix"], native


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--root", type=Path, required=True, help="Directory prepared by prep.py"
    )
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args()
    cache = args.root.resolve() / "cache"
    reference = Path(__file__).resolve().parents[1] / "ensembles/results/fit_hashes.csv"
    with reference.open(newline="") as handle:
        rows = list(csv.DictReader(handle))
    keys = {
        f"{data}_{seed}_{family}"
        for data in ("Breast", "Heart", "Diabetes", "Support")
        for seed in range(2028, 2058)
        for family in ("RF", "GB", "HB")
    }
    if len(rows) != len(keys) or {row["key"] for row in rows} != keys:
        raise ValueError("Incomplete reference manifest")
    dest = cache / "fitted"
    if dest.exists() and any(dest.glob("*.joblib")):
        raise FileExistsError("Use a separate working copy to preserve existing fits")
    dest.mkdir(parents=True, exist_ok=True)
    rows.sort(key=lambda row: row["key"].split("_")[1])
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        fits = pool.map(fit_one, [(cache, row) for row in rows])
        manifest = []
        for count, result in enumerate(fits, 1):
            manifest.append(result)
            if count % 12 == 0:
                print(f"{count}/{len(rows)} score hashes verified", flush=True)
    output = args.root / "results" / "native_hashes.csv"
    output.parent.mkdir(exist_ok=True)
    with output.open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["key", "N", "matrix", "native"])
        writer.writerows(sorted(manifest))


if __name__ == "__main__":
    main()
