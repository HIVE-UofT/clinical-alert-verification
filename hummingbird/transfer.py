"""Score the new implementation and archive aligned thresholds and replay outputs.
No target predictions are needed to compute any replay or priority list.
"""

import argparse
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import os
from pathlib import Path
import sys
from bundles import pack

for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[name] = "1"

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent / d) for d in ("ensembles", "replay")]
import joblib
import numpy as np
import pandas as pd
import torch
from hummingbird.ml import convert, constants
from ensemble_trace import trace_all, _trees
from numerical_replay import multiple
from refit import digest


def check_lock():
    if not __debug__:
        raise RuntimeError("Run with Python assertions enabled")
    for line in (HERE / "lock.sha256").read_text().splitlines():
        expected, f = line.split()
        if sha256((HERE.parent / f).read_bytes()).hexdigest() != expected:
            raise ValueError("Changed protocol or algorithm: " + f)


def align(tgt, model, family):
    (op,) = [m for m in tgt.model.modules() if hasattr(m, "thresholds")]
    trees = list(_trees(model))
    assert op.num_trees == len(trees) and op.decision_cond == torch.le

    def array(name):
        return (
            getattr(op, name)
            .detach()
            .cpu()
            .numpy()
            .reshape(len(trees), op.num_nodes, -1)
        )

    l, r, f, s, val = map(
        array, ("lefts", "rights", "features", "thresholds", "values")
    )
    assert s.dtype == val.dtype == np.float32
    check = dict(
        splits=0,
        moved=0,
        nonnearest=0,
        zero_splits=0,
        zero_leaves=0,
        leaves=0,
        other_leaf=0,
    )
    cuts = []
    for i, (left, right, feature, threshold, value) in enumerate(trees):
        ii = np.arange(len(left))
        inside = left >= 0
        branch, leaf = ii[inside], ii[~inside]
        assert np.array_equal(l[i, ii, 0], np.where(inside, left, ii))
        assert np.array_equal(r[i, ii, 0], np.where(inside, right, ii))
        assert np.array_equal(f[i, branch, 0], feature[branch])
        a, b = threshold[branch], s[i, branch, 0]
        assert np.isfinite(b).all()
        cuts.append(b)
        check["splits"] += len(a)
        check["moved"] += (a != b.astype(float)).sum()
        check["nonnearest"] += (a.astype("f") != b).sum()
        check["zero_splits"] += (a == 0).sum()
        v = value[leaf] / (len(trees) if family == "RF" else 1)
        stored = val[i, leaf, -1]
        assert np.isfinite(stored).all()
        check["leaves"] += len(v)
        check["zero_leaves"] += (v == 0).sum()
        check["other_leaf"] += (v.astype("f") != stored).sum()
    return np.concatenate(cuts), check


def run(task):
    root, key = task
    data, seed, family = key.split("_")
    cache = root / "cache"
    d = cache / "fitted" / key
    model = joblib.load(d.with_suffix(".joblib"))
    with np.load(cache / f"{data}_{seed}.npz") as z:
        x = np.ascontiguousarray(z["X"], dtype=float)
    w = np.ascontiguousarray(x, dtype=np.float32)
    if not np.isfinite(w).all() or list(model.classes_) != [0, 1]:
        raise ValueError(key)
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
    cuts, check = align(target, model, family)
    trace = trace_all(model, x, {"torch32": w.astype(float)})
    p = trace["native"]
    with np.load(d.with_suffix(".npz")) as z:
        np.testing.assert_array_equal(z["native"], p)
    v = x if family == "HB" else w.astype(float)
    replay = multiple(
        model, x, {"joint": (w.astype(float), cuts), "split": (v, cuts)}, p
    )
    with torch.no_grad():
        proba = target.predict_proba(w)
    assert proba.shape == (len(p), 2) and proba.dtype == np.float32
    assert np.isfinite(proba).all()
    check["out_of_range"] = np.count_nonzero((proba[:, 1] < 0) | (proba[:, 1] > 1))
    check["max_row_error"] = np.max(abs(proba.astype(float).sum(axis=1) - 1))
    q = proba[:, 1].copy()
    row = dict(
        key=key,
        n=len(p),
        matrix=digest(x),
        native=digest(p),
        cuts=digest(cuts),
        target=digest(q),
        **check,
    )
    file = root / "targets" / f"{key}.npz"
    np.savez_compressed(
        file,
        cuts=cuts,
        p=p,
        q=q,
        near=trace["near_torch32"],
        sim=trace["sim_torch32"],
        accum=trace["sum32_torch32"],
        **replay,
    )
    return row


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--out", type=Path, default=HERE)
    args = parser.parse_args()
    check_lock()
    root = args.root.resolve()
    expected = pd.read_csv(root / "results/native_hashes.csv")
    keys = sorted(expected.key)
    assert len(set(keys)) == len(keys) == 360
    (root / "targets").mkdir(exist_ok=True)
    (args.out / "results").mkdir(exist_ok=True, parents=True)
    rows = []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for i, row in enumerate(pool.map(run, [(root, k) for k in keys]), 1):
            if i % 10 == 0:
                print(i, row["key"], flush=True)
            rows.append(row)
    df = pd.DataFrame(rows)
    for col in ["native", "matrix"]:
        assert (
            df.set_index("key")[col] == expected.set_index("key").loc[keys, col]
        ).all()
    df.to_csv(args.out / "results/manifest.csv", index=False)
    pack(root / "targets", args.out, keys)


if __name__ == "__main__":
    main()
