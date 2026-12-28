"""Offline audit of the ensemble alert grid and reported detection probabilities.

No training or scoring library is imported. Use --prior reference_histogram.zip to
also compare the histogram boosting results with the three-dataset reference.
The probability check uses the supplied group counts, not individual selections.
"""

import argparse
import hashlib
import io
import json
from contextlib import nullcontext
from itertools import product
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "results"
SCORES = ROOT / "cache" / "fitted"
SETS = {"Breast": 228, "Heart": 122, "Diabetes": 28608, "Support": 3642}
MODELS = ("RF", "GB", "HB")
WIRES = ("d4", "d6", "d8", "d10", "d12", "d15", "binary32", "half")
CUTS = (0.20, 0.35, 0.50)
RULES = "random gini distance scaled nearest split combined round_tie bound replay aware aggregate hybrid".split()
BUDGETS = (5, 10, 20, 30, 40, 50, 60, 70, 80, 90, 100)
FIT = ["data", "seed", "model"]
POOL = FIT + ["wire", "t", "inclusive"]
SAMPLE = POOL + ["rule", "B"]


def read_csv(name):
    return pd.read_csv(OUT / name, float_precision="round_trip")


def integral(frame, names):
    for col in names:
        x = frame[col].to_numpy()
        assert np.isfinite(x).all() and np.equal(x, np.floor(x)).all(), col


def probabilities(frame):
    """Multiply successive conditional miss probabilities without replacement."""
    n, d, s, f, a, c, h, b = (frame[k].to_numpy(dtype=np.int64) for k in "NDSFachB")
    remaining = b - a - c
    assert (d > 0).all() and (n >= b).all()
    # The priority set, deterministic rows and residual set are disjoint.
    pieces = (
        s,
        f,
        s - f,
        c,
        h,
        c - h,
        n - s - c,
        d - f - h,
        n - s - c - d + f + h,
        a,
        s - a,
        remaining,
    )
    assert np.minimum.reduce(pieces).min() >= 0
    assert ((c + a) <= (4 * b) // 5).all()
    miss = (h == 0).astype(float)
    for size, changed, draws in ((s, f, a), (n - c - a, d, remaining)):
        for k in range(int(draws.max())):
            active = (k < draws) & (miss > 0.0)
            if not active.any():
                break
            # At the first forced hit the miss probability becomes zero.
            miss[active] *= 1 - changed[active] / (size[active] - k)
    target = frame.P.to_numpy()
    assert np.isfinite(target).all() and frame.P.between(0.0, 1.0).all()
    assert (miss >= 0).all() and (miss <= 1).all()
    delta = abs(1 - miss - target)
    assert delta.max() < 1e-12, (frame.iloc[delta.argmax()].to_dict(), delta.max())
    # Near an exact equality, the reported value, computed using integer counts,
    # should decide which side of the target the comparison occupies.
    assert not (
        ((1 - miss >= 0.95) != (target >= 0.95)) & (abs(target - 0.95) > 1e-12)
    ).any()
    return delta.max()


def check_plans(alerts):
    plans = read_csv("policies.csv.gz")
    assert not plans.duplicated(SAMPLE).any(), "Duplicate evaluation row"
    assert not plans[SAMPLE].isna().any().any()
    integral(plans, ["B", "N", "D", "S", "F", "a", "c", "h", "seed", "inclusive"])
    eligible = alerts.loc[(alerts.D > 0) & alerts.t.isin(CUTS), POOL + ["N", "D"]]
    assert set(plans.rule).issubset(RULES) and set(plans.B).issubset(BUDGETS)
    # With unique keys, valid pool membership and this row count, every affected
    # test set must have every rule and budget exactly once.
    assert len(plans) == len(eligible) * len(BUDGETS) * len(RULES), (
        len(plans),
        len(eligible),
        set(plans.rule),
        set(plans.B),
    )
    matched = (
        plans[POOL + ["N", "D"]]
        .drop_duplicates()
        .merge(
            eligible, on=POOL + ["N", "D"], how="outer", indicator=True, validate="1:1"
        )
    )
    assert matched._merge.eq("both").all(), "Pool denominators disagree"
    err = max(
        (probabilities(plans.iloc[j : j + 40000]) for j in range(0, len(plans), 40000)),
        default=0.0,
    )
    print(
        f"Checked {len(plans):,} probability rows from {len(eligible):,} affected comparisons. Maximum absolute error {err:.3g}."
    )


def check_prior(previous, data, seed, scores):
    key = f"next/{data}_{seed}_std_HGB.npz"
    with np.load(io.BytesIO(previous.read(key)), allow_pickle=False) as old:
        for before, after in (
            ("native", "native"),
            ("PMML", "d10"),
            ("ONNX", "binary32"),
        ):
            x, y = old[before], scores[after]
            assert x.shape == y.shape, (key, before, x.shape, y.shape)
            assert np.array_equal(x, y), (
                key,
                before,
                "changed values",
                int(np.count_nonzero(x != y)),
                "max abs",
                float(np.max(abs(x - y))),
            )


def audit(inputs, alerts, partial, prior):
    expected = set(product(SETS, range(2028, 2058), MODELS))
    if alerts is not None:
        integral(alerts, ["seed", "inclusive", "N", "D", "added", "ties"])
        assert not alerts[POOL].isna().any().any()
        assert not alerts.duplicated(POOL).any()
        table = alerts.set_index(POOL)[["N", "D", "added", "ties"]].T.to_dict("list")
        fits = set(alerts[FIT].drop_duplicates().itertuples(index=False, name=None))
        assert len(table) == len(fits) * len(WIRES) * 19 * 2
    else:
        assert partial
        fits = {k for k in expected if (SCORES / ("%s_%d_%s.npz" % k)).is_file()}
    assert fits and (fits <= expected if partial else fits == expected), (
        len(fits),
        "missing fits",
        sorted(expected - fits)[:5],
        "unexpected",
        sorted(fits - expected)[:5],
    )
    nprior = nalerts = nrows = above = below = 0
    for key in sorted(fits):
        data, seed, model = key
        base = SCORES / ("%s_%d_%s" % key)
        manifest = base.with_suffix(".json")
        with np.load(base.with_suffix(".npz"), allow_pickle=False) as archive:
            assert set(archive.files) == {"native", *WIRES}
            scores = {wire: archive[wire] for wire in archive.files}
        p = scores["native"]
        n = SETS[data]
        assert (
            p.shape == (n,)
            and np.isfinite(p).all()
            and p.min() >= 0.0
            and p.max() <= 1.0
        ), base
        if manifest.exists():
            meta = json.loads(manifest.read_text())
            assert meta["key"] == base.name and meta["N"] == n
            assert meta["matrix"] == inputs.loc[(data, seed), "matrix"], key
            assert meta["native"] == hashlib.sha256(p.tobytes()).hexdigest(), key
        if prior and model == "HB" and data != "Support":
            check_prior(prior, data, seed, scores)
            nprior += 1
        for wire in WIRES:
            q = scores[wire]
            assert q.shape == p.shape and np.isfinite(q).all(), (key, wire)
            # Record any excursions outside the probability interval. Never clip.
            below += int(np.count_nonzero(q < 0))
            above += int(np.count_nonzero(q > 1))
            assert q.min() >= -1e-5 and q.max() <= 1 + 1e-5, (
                key,
                wire,
                q.min(),
                q.max(),
            )
            nrows += n
            if alerts is None:
                continue
            for j in range(1, 20):
                t = j / 20
                tied = p == t
                for inc, op in enumerate((np.greater, np.greater_equal)):
                    before, after = op(p, t), op(q, t)
                    add = after & ~before
                    lost = before & ~after
                    diff = add | lost
                    pool = key + (wire, t, inc)
                    wanted = [n, diff.sum(), add.sum(), (tied & diff).sum()]
                    recorded = table.pop(pool)
                    assert wanted == recorded, (pool, wanted, recorded)
                    nalerts += 1
    if alerts is not None:
        assert not table
        print(
            f"Reconstructed {nalerts:,} alert rows at 19 cutoffs with both operators."
        )
    print(
        f"Checked {len(fits)} fits, {nrows:,} exported predictions. Below 0: {below}. Above 1: {above}."
    )
    if prior:
        assert partial or nprior == 90
        print(
            f"Matched {nprior} reference HB fits exactly for native, PMML d10 and ONNX binary32."
        )


def main():
    if not __debug__:
        raise SystemExit("Enable Python assertions to perform the checks.")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--partial",
        action="store_true",
        help="Check completed fits or a partial table while jobs run",
    )
    parser.add_argument("--prior", type=Path, help="Reference HB scores, reference_histogram.zip")
    args = parser.parse_args()
    inputs = pd.read_csv(ROOT / "reference_hashes.csv").set_index(
        ["data", "seed"], verify_integrity=True
    )
    alerts = None
    if not args.partial or (OUT / "alerts.csv").exists():
        alerts = read_csv("alerts.csv")
    with ZipFile(args.prior) if args.prior else nullcontext() as prior:
        audit(inputs, alerts, args.partial, prior)
    if alerts is not None and (not args.partial or (OUT / "policies.csv.gz").exists()):
        check_plans(alerts)
    else:
        print("Policy tables not checked.")
    print(
        "Partial checks passed." if args.partial else "Ensemble numerical audit passed."
    )


if __name__ == "__main__":
    main()
