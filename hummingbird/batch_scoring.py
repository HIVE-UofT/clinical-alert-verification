"""Post hoc check of the Hummingbird joint policy on actual short batches and single queries.

The archived full-batch responses are used only after selection. For each fit
restart the random generator at 2027 and draw the unreserved slots uniformly
without replacement. This checks one realisation, not the detection probability.
"""

import argparse
from concurrent.futures import ProcessPoolExecutor
import os
from pathlib import Path

for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[name] = "1"

from transfer import check_lock, align, digest
from ranking import rank
from hummingbird.ml import convert, constants
import joblib
import numpy as np
import pandas as pd
import torch

HERE = Path(__file__).resolve().parent
CUTOFF = 0.50


def select(z):
    trace = {
        "native": z["p"],
        "near_torch32": z["near"],
        "joint_torch32": z["joint"],
        "sum32_torch32": z["accum"],
    }
    priority = rank(trace, CUTOFF, "torch32", "joint")[:4]
    pool = np.setdiff1d(np.arange(len(z["p"])), priority)
    draw = np.random.default_rng(2027).choice(
        pool, size=5 - len(priority), replace=False
    )
    idx = np.r_[priority, draw]
    assert len(idx) == len(np.unique(idx)) == 5
    return idx, len(priority)


def score(target, x):
    with torch.no_grad():
        q = target.predict_proba(x)
    assert q.shape == (len(x), 2) and q.dtype == np.float32 and np.isfinite(q).all()
    return q[:, 1].astype(float)


def run(task):
    root, expected = task
    key = expected["key"]
    data, seed, family = key.split("_")
    cache = root / "cache"
    with np.load(root / "targets" / f"{key}.npz") as z:
        idx, n_priority = select(z)
        p, full = z["p"], z["q"]
        assert digest(p) == expected["native"] and digest(full) == expected["target"]
        changed = (p > CUTOFF) != (full.astype(float) > CUTOFF)
    with np.load(cache / f"{data}_{seed}.npz") as z:
        x = np.ascontiguousarray(z["X"], dtype=float)
    assert digest(x) == expected["matrix"]
    inputs = np.ascontiguousarray(x[idx], dtype=np.float32)
    model = joblib.load(cache / "fitted" / f"{key}.joblib")
    assert np.isfinite(inputs).all() and list(model.classes_) == [0, 1]
    target = convert(
        model,
        "torch",
        device="cpu",
        extra_config={
            constants.TREE_IMPLEMENTATION: "tree_trav",
            constants.TREE_OP_PRECISION_DTYPE: "float32",
            constants.N_THREADS: 1,
        },
    )
    cuts, _ = align(target, model, family)
    assert digest(cuts) == expected["cuts"]
    five = score(target, inputs)
    single = np.concatenate([score(target, inputs[i : i + 1]) for i in range(5)])
    return pd.DataFrame(
        dict(
            key=key,
            D=int(changed.sum()),
            slot=np.arange(1, 6),
            priority=np.arange(5) < n_priority,
            index_zero_based=idx,
            source=p[idx],
            full=full[idx].astype(float),
            five=five,
            single=single,
        )
    )


def report(rows):
    affected = rows.groupby("key").D.first() > 0
    print(
        "Post hoc, one draw per fit:",
        len(rows),
        "records,",
        len(affected),
        "fits,",
        int(affected.sum()),
        "affected at 0.50",
    )
    for col in ("full", "five", "single"):
        diff = (rows[col] - rows.full).abs()
        alert = (rows[col] > CUTOFF) != (rows.full > CUTOFF)
        changed = (rows[col] > CUTOFF) != (rows.source > CUTOFF)
        detected = changed.groupby(rows.key).any()
        missed = affected & ~detected
        print(
            col,
            "vs full: probabilities",
            int((diff > 0).sum()),
            "max",
            diff.max(),
            "alerts",
            int(alert.sum()),
            "selected changes",
            int(changed.sum()),
            "affected fits missed",
            int(missed.sum()),
            "newly affected",
            int((~affected & detected).sum()),
        )
        if missed.any():
            print("Missed:", list(missed[missed].index))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=HERE)
    parser.add_argument("--workers", type=int, choices=[1, 2, 3], default=3)
    args = parser.parse_args()
    check_lock()
    root = args.root.resolve()
    folder = args.out / "results"
    mf = pd.read_csv(folder / "manifest.csv")
    assert len(mf) == mf.key.nunique() == 360
    tasks = [(root, r) for r in mf.to_dict("records")]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        records = []
        for i, fit in enumerate(pool.map(run, tasks), 1):
            records.append(fit)
            if i % 60 == 0:
                print(i, "fits", flush=True)
    results = pd.concat(records, ignore_index=True)
    assert len(results) == 1800
    results.to_csv(folder / "batch_scoring.csv", index=False)
    report(results)


if __name__ == "__main__":
    main()
