"""Cross-check PyTorch alerts, the split selector and paired ONNX outputs.

With --root, also test nearest binary32 conversion in a fresh in-memory copy
of each fitted scikit-learn estimator. Its stored file is never changed.
"""

import argparse
from hashlib import sha256
from io import BytesIO
from math import comb
import os
from pathlib import Path
import sys
from zipfile import ZipFile

for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[name] = "1"

import numpy as np
import pandas as pd
from bundles import entries

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "replay"))
from scores import read_scores


def narrow(values):
    return values.astype(np.float32).astype(np.float64)


def nearest_control(root, key, z):
    import joblib

    cache = root / "cache"
    model = joblib.load(cache / "fitted" / f"{key}.joblib")
    split, family = key.rsplit("_", 1)
    with np.load(cache / f"{split}.npz") as a:
        x = a["X"]
    if family == "HB":
        nodes = [step.nodes for (step,) in model._predictors]
        arrays = [(n["num_threshold"], n["is_leaf"] == 0) for n in nodes]
    else:
        trees = [e.tree_ for e in np.asarray(model.estimators_).ravel()]
        arrays = [(tree.threshold, tree.children_left >= 0) for tree in trees]
    for values, internal in arrays:
        values[internal] = narrow(values[internal])
    rounded = np.concatenate([values[internal] for values, internal in arrays])
    np.testing.assert_array_equal(rounded, z["cuts"].astype(np.float64))
    test = pd.DataFrame(narrow(x), columns=model.feature_names_in_)
    risk = model.predict_proba(test)[:, 1]
    np.testing.assert_allclose(risk, z["joint"], rtol=0, atol=2e-14)
    for t in (0.20, 0.35, 0.50):
        np.testing.assert_array_equal(risk > t, z["joint"] > t)


def control(key, t, z, ox, ref):
    p = z["p"]
    assert z["q"].dtype == np.float32 and p.dtype == ox.dtype == np.float64
    q = z["q"].astype(np.float64)
    actual = (q > t) != (p > t)
    old = (ox > t) != (p > t)
    joint = (z["joint"] > t) != (p > t)
    split = (z["split"] > t) != (p > t)
    rounded = (narrow(z["joint"]) > t) != (p > t)
    missed = actual & ~joint
    candidates = np.flatnonzero(split)
    hits = np.flatnonzero(actual[candidates])
    assert actual.sum() == ref.D and joint.sum() == ref.joint
    assert (actual & joint).sum() == ref.joint_tp
    assert split.sum() == ref.split and len(hits) == ref.split_tp
    # Independent five-query split rule and hypergeometric detection check.
    reserve = candidates[:1]
    flagged = z["near"].copy()
    flagged[reserve] = False
    tie = np.random.default_rng(2027).permutation(len(p))
    order = np.lexsort((tie, np.abs(p - t)))
    selected = np.r_[reserve, order[flagged[order]]][:4]
    available = len(p) - len(selected)
    draws = 5 - len(selected)
    d = int(actual.sum())
    passed = 0
    if d:
        hit = actual[selected].any()
        prob = 1.0 if hit else 1 - comb(available - d, draws) / comb(available, draws)
        assert abs(prob - ref.split_5_P) < 1e-12
        passed = int(prob >= 0.95)
    return dict(
        key=key,
        t=t,
        changes=d,
        onnx_changes=old.sum(),
        shared=(actual & old).sum(),
        split_candidates=len(candidates),
        split_tp=len(hits),
        first_true_split_position=int(hits[0]) + 1 if len(hits) else 0,
        split_pass_5=passed,
        joint_tp=(joint & actual).sum(),
        rounded_joint_fp=(rounded & ~actual).sum(),
        rounded_joint_fn=(actual & ~rounded).sum(),
        missed=missed.sum(),
        missed_native_at_cut=(missed & (p == t)).sum(),
        missed_joint_at_cut=(missed & (z["joint"] == t)).sum(),
        missed_q_at_float_cut=(missed & (q == float(np.float32(t)))).sum(),
        missed_also_onnx=(missed & old).sum(),
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    parser.add_argument(
        "--root", type=Path, help="Working directory with trusted native refits"
    )
    args = parser.parse_args()
    out = args.root / "results"
    mf = pd.read_csv(out / "manifest.csv").set_index("key")
    ref = pd.read_csv(out / "comparisons.csv.gz").set_index(
        ["data", "seed", "model", "t"]
    )
    rows = []
    with ZipFile(Path(os.environ["BASE_RUN"]) / "replay/scores.zip") as ox:
        for key, raw in entries(args.root, mf.index):
            with np.load(BytesIO(raw)) as a:
                z = dict(a)
            for field, column in [("q", "target"), ("p", "native"), ("cuts", "cuts")]:
                assert sha256(z[field].tobytes()).hexdigest() == mf.at[key, column]
            if args.root is not None:
                nearest_control(args.root, key, z)
            scores = read_scores(ox, key)
            np.testing.assert_array_equal(scores["native"], z["p"])
            dataset, seed, family = key.split("_")
            for t in (0.20, 0.35, 0.50):
                r = ref.loc[dataset, int(seed), family, t]
                rows.append(control(key, t, z, scores["binary32"], r))
    table = pd.DataFrame(rows).sort_values(["key", "t"], ignore_index=True)
    path = (HERE / "results" if args.check else out) / "controls.csv"
    if args.check:
        pd.testing.assert_frame_equal(table, pd.read_csv(path), check_dtype=False)
    else:
        table.to_csv(path, index=False)
    print(table.drop(columns=["key", "first_true_split_position"]).groupby("t").sum().T)


if __name__ == "__main__":
    main()
