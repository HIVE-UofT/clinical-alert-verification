"""Retrospective test of ensemble selectors on archived single CARTs.

Run after preprocessing with python ensembles/ensemble_cart.py from the root holding
numbers.zip, single_trees/predictions.zip and single_trees/results/policies.csv.gz. No fit or
new scoring run is performed. The two input utilities reproduce single-tree policy.py.
"""

import argparse
import io
import json
import math
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd
from ensemble_select import plans, allocation

ROOT = Path(__file__).resolve().parent
WIRES = ("d4", "d6", "d8", "d10", "d12", "d15", "binary32", "half")
CUTS = (0.2, 0.35, 0.5)
BUDGETS = (5, 50)
COMMON = "random gini distance scaled nearest split combined round_tie bound replay aware".split()
COLUMNS = "data seed model wire t inclusive rule B N D S F a c h P".split()


def transport(X, wire):
    if wire == "binary32":
        return X.astype("f").astype(float)
    if wire == "half":
        return X.astype("e").astype(float)
    return np.array(
        json.loads(
            pd.DataFrame(X).to_json(orient="values", double_precision=int(wire[1:]))
        )
    )


def trace(X, a, Y, wire):
    """Source traversal followed by a separate traversal on transmitted values."""
    L, R, F, S = [a[k] for k in ("left", "right", "feature", "threshold")]
    n = len(X)
    node = np.zeros(n, int)
    near = np.zeros(n, bool)
    raw = np.full(n, np.inf)
    scaled = raw.copy()
    active = np.arange(n)
    while len(active):
        active = active[L[node[active]] >= 0]
        j = node[active]
        s = S[j]
        x = X[active, F[j]]
        v = x.astype("f").astype(float)
        w = Y[active, F[j]]
        u = np.spacing(abs(s).astype("f")).astype(float)
        near[active] |= abs(v - s) <= abs(w - v) + u
        raw[active] = np.minimum(raw[active], abs(x - s))
        scaled[active] = np.minimum(scaled[active], abs(x - s) / u)
        node[active] = np.where(v <= s, L[j], R[j])
    np.testing.assert_array_equal(a["positive"][node], a["native"])
    node.fill(0)
    active = np.arange(n)
    while len(active):
        active = active[L[node[active]] >= 0]
        j = node[active]
        node[active] = np.where(Y[active, F[j]] <= S[j], L[j], R[j])
    sim = a["positive"][node]
    # A single tree has only one contribution, so no accumulation is necessary.
    return {
        "native": a["native"],
        "raw": raw,
        "scaled": scaled,
        "near_" + wire: near,
        "sim_" + wire: sim,
        "sum32_" + wire: sim.astype("f").astype(float),
    }


def evaluate(source, exported, key, wire):
    p = source["native"]
    n = len(p)
    if exported.shape != p.shape or not np.isfinite(exported).all():
        raise ValueError(key)
    for t in CUTS:
        z = (p > t) != (exported > t)
        d = int(z.sum())
        if not d:
            continue
        for rule, (front, pool) in plans(source, t, wire).items():
            s = len(pool)
            f = int(z[pool].sum())
            for b in BUDGETS:
                c, a = allocation(rule, b, front, pool)
                h = int(z[front[:c]].sum())
                r = b - c - a
                total = math.comb(s, a) * math.comb(n - c - a, r)
                missed = 0
                if not h and s - f >= a and n - c - a - d >= r:
                    missed = math.comb(s - f, a) * math.comb(n - c - a - d, r)
                yield (
                    *key,
                    wire,
                    t,
                    0,
                    rule,
                    b,
                    n,
                    d,
                    s,
                    f,
                    a,
                    c,
                    h,
                    (total - missed) / total,
                )


def read(z, name, fields=None):
    with np.load(io.BytesIO(z.read(name + ".npz")), allow_pickle=False) as x:
        return {k: x[k] for k in (fields or x.files)}


def generate(prior):
    hashes = pd.read_csv(ROOT / "reference_hashes.csv").set_index(["data", "seed"])
    with (
        ZipFile(prior / "numbers.zip") as source,
        ZipFile(prior / "single_trees/predictions.zip") as scores,
    ):
        models = ("Tree", "Leaf20")
        groups = sorted({name.rsplit("_", 1)[0] for name in scores.namelist()})
        expected = {g + "_" + m + ".npz" for g in groups for m in models}
        if len(groups) != 120 or expected != set(scores.namelist()):
            raise ValueError("Expected the 240 single-tree CARTs.")
        for n, group in enumerate(groups, 1):
            data, seed, mode = Path(group).name.split("_")
            if mode != "std":
                raise ValueError(group)
            if group + ".npz" in source.namelist():
                X = read(source, group, ["X"])["X"]
            else:
                path = ROOT / "cache" / f"{data}_{seed}.npz"
                if not path.exists():
                    raise FileNotFoundError(
                        "Run ensembles/acquire.py and ensembles/prep.py first."
                    )
                with np.load(path, allow_pickle=False) as prepared:
                    X = prepared["X"]
                import hashlib

                assert (
                    hashlib.sha256(X.tobytes()).hexdigest()
                    == hashes.loc[(data, int(seed)), "matrix"]
                )
            trees = {
                m: read(
                    source,
                    group + "_" + m,
                    ["left", "right", "feature", "threshold", "positive", "native"],
                )
                for m in models
            }
            exports = {m: read(scores, group + "_" + m) for m in models}
            for wire in WIRES:
                Y = transport(X, wire)
                for m in models:
                    tr = trace(X, trees[m], Y, wire)
                    q = exports[m]["onnx" if wire == "binary32" else wire]
                    yield from evaluate(tr, q, (data, int(seed), m), wire)
            if n % 10 == 0:
                print(f"Checked {n * 2}/240 CARTs", flush=True)


def verify(frame, prior):
    def extract(df):
        keep = (
            df.rule.isin(COMMON)
            & df.B.isin(BUDGETS)
            & df.t.isin(CUTS)
            & (df.inclusive == 0)
            & (df.D > 0)
        )
        return df.loc[keep, COLUMNS]

    path = prior / "single_trees/results/policies.csv.gz"
    old = pd.concat(
        extract(chunk)
        for chunk in pd.read_csv(path, chunksize=100000, float_precision="round_trip")
    )
    current = extract(frame)
    keys = COLUMNS[:8]
    pd.testing.assert_frame_equal(
        current.set_index(keys, verify_integrity=True).sort_index(),
        old.set_index(keys, verify_integrity=True).sort_index(),
        check_exact=True,
    )
    if frame.duplicated(keys).any() or len(frame) != 2306 * 13 * 2:
        raise ValueError("Unexpected set of comparisons")
    print(f"Exact match to {len(current):,} single-tree rows across {len(COMMON)} shared rules.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prior", type=Path, default=ROOT.parent)
    args = parser.parse_args()
    df = pd.DataFrame(generate(args.prior), columns=COLUMNS)
    verify(df, args.prior)
    path = ROOT / "results" / "cart_checks.csv"
    path.parent.mkdir(exist_ok=True)
    df.to_csv(path, index=False)
    for name, data in [("Strict 0.50", df[df.t == 0.5]), ("Three strict cutoffs", df)]:
        print(name)
        print(
            data.assign(target=data.P >= 0.95)
            .groupby(["rule", "B"])
            .target.sum()
            .unstack()
        )


if __name__ == "__main__":
    main()
