"""single-tree offline audit from numeric arrays and tables. Python, NumPy and pandas only.

The exported scores are supplied inputs. Recreate them with readers.py for a
runtime test. This checker does not import the study's policy or evaluator.
"""

from pathlib import Path
from zipfile import ZipFile
import io
import numpy as np
import pandas as pd

BASE = Path(__file__).resolve().parent
OUTPUT = BASE / "results"
FIT = ["data", "seed", "model"]
SET = FIT + ["wire"]
POOL = SET + ["t", "inclusive"]
PLAN = POOL + ["rule", "B"]
WIRES = ("d4", "d6", "d8", "d10", "d12", "d15", "binary32", "half")
CUTS = (0.2, 0.35, 0.5)
RULES = (
    "random split distance combined split30 split10 round_tie absolute abscombined "
    "nearest scaled leaf edge gini alert band aware bound replay expanded"
).split()
BUDGETS = [5, 10, 20, 30, 40, 50, 60, 70, 80, 90, 100]


def csv(name):
    return pd.read_csv(OUTPUT / name, float_precision="round_trip")


def read(z, name):
    with np.load(io.BytesIO(z.read(name)), allow_pickle=False) as file:
        return dict(file)


def conditionals(frame):
    """Chance of at least one hit by a sequential miss calculation."""
    n, d, s, f, a, c, h = (frame[k].to_numpy() for k in "NDSFach")
    rest = frame.B.to_numpy() - a - c
    assert (
        np.minimum.reduce(
            [
                s,
                d,
                f,
                s - f,
                n - s - c,
                d - h - f,
                n - s - c - d + h + f,
                a,
                s - a,
                c,
                h,
                c - h,
                rest,
                n - a - c - rest,
            ]
        )
        >= 0
    ).all()
    miss = np.array(h == 0, dtype=np.float64)
    for size, bad, draws in ((s, f, a), (n - a - c, d, rest)):
        for offset in range(int(draws.max())):
            use = (draws > offset) & (miss > 0)
            miss[use] *= np.maximum(0, 1 - bad[use] / (size[use] - offset))
    delta = abs((1 - miss) - frame.P.to_numpy())
    assert (frame.P.between(0, 1)).all() and delta.max() < 1e-12
    return delta.max()


def checks_on_counts(alerts):
    plans = csv("policies.csv.gz")
    assert not plans.duplicated(PLAN).any()
    affected = alerts.loc[alerts.t.isin(CUTS) & (alerts.D > 0), POOL + ["N", "D"]]
    match = plans.merge(affected, on=POOL + ["N", "D"], how="inner", validate="m:1")
    assert len(match) == len(plans)
    for rule in RULES:
        rows = plans[plans.rule == rule]
        budgets = [50] if rule in ("leaf", "edge") else BUDGETS
        assert set(rows.B) == set(budgets) and len(rows) == len(affected) * len(budgets)
    assert set(plans.rule) == set(RULES)
    err = max(
        conditionals(plans.iloc[i : i + 50000]) for i in range(0, len(plans), 50000)
    )
    print(
        f"{len(plans):,} probability rows in {len(affected):,} affected comparisons. "
        f"Maximum absolute error {err:.3g}.",
        flush=True,
    )


def check_scores(alerts):
    """Recalculate both equality conventions, counting changes with Boolean masks."""
    flags = csv("flags.csv").set_index(SET, verify_integrity=True)
    assert len(flags) == 240 * 8
    batches = csv("service.csv").set_index(FIT).sort_index()
    assert len(batches) == 1200
    tab = alerts.set_index(POOL, verify_integrity=True)
    assert len(tab) == 240 * 8 * 19 * 2
    expected = tab[["N", "D", "added", "ties", "outsideOld"]].T.to_dict("list")
    info = flags[["N", "old", "above1e6", "maximum", "unequalF32"]].T.to_dict("list")
    with (
        ZipFile(BASE.parent / "numbers.zip") as inputs,
        ZipFile(BASE / "predictions.zip") as scores,
    ):
        names = [
            k
            for k in inputs.namelist()
            if k.endswith(("_std_Leaf20.npz", "_std_Tree.npz"))
        ]
        assert len(names) == 240 and sorted(names) == sorted(scores.namelist())
        for name in names:
            dataset, seed, _, model = Path(name).stem.split("_")
            fit = (dataset, int(seed), model)
            source = read(inputs, name)
            p = source["native"]
            old = source["split"]
            qmap = read(scores, name)
            qmap["binary32"] = qmap.pop("onnx")
            assert set(qmap) == set(WIRES)
            assert np.array_equal(qmap["d10"], source["PMML"])
            assert np.array_equal(qmap["binary32"], source["ONNX"])
            for wire, q in qmap.items():
                assert q.shape == p.shape and np.all((q >= 0) & (q <= 1))
                key = fit + (wire,)
                e = np.abs(p - q)
                assert info.pop(key) == [
                    len(p),
                    old.sum(),
                    (e > 1e-6).sum(),
                    e.max(),
                    (q != p.astype("f").astype(float)).sum(),
                ]
                for t in (i / 20 for i in range(1, 20)):
                    for inc, op in enumerate((np.greater, np.greater_equal)):
                        before, after = op(p, t), op(q, t)
                        added = after & ~before
                        lost = before & ~after
                        changed = added | lost
                        values = [
                            p.size,
                            changed.sum(),
                            added.sum(),
                            (changed & (p == t)).sum(),
                            (changed & ~old).sum(),
                        ]
                        assert expected.pop(key + (t, inc)) == values, (key, t, inc)
            trials = batches.loc[[fit]]
            assert set(trials.rule) == {
                "aware",
                "random",
                "combined",
                "split",
                "distance",
            }
            for r in trials.itertuples():
                ix = np.fromstring(r.row_positions, sep=",", dtype=int)
                assert (
                    r.excess_status == 429 and ix.size == len(set(ix)) == r.budget == 50
                )
                assert ix.min() >= 0 and ix.max() < p.size and r.N == len(p)
                z = (p > r.cutoff) != (qmap["binary32"] > r.cutoff)
                assert z.sum() == r.D and z[ix].sum() == r.changed
                assert (
                    r.first_query == np.argmax(z[ix]) + 1
                    if z[ix].any()
                    else np.isnan(r.first_query)
                )
    assert not expected and not info
    print(
        f"Checked {len(tab):,} alert rows and {len(flags):,} score summaries. "
        f"Reconstructed all {len(batches):,} sampled HTTP results."
    )


def main():
    if not __debug__:
        raise SystemExit("Run with Python assertions enabled")
    alerts = csv("alerts.csv")
    checks_on_counts(alerts)
    check_scores(alerts)
    print("All single-tree audit checks passed.")


if __name__ == "__main__":
    main()
