"""Create the tables for the ensemble extension, keeping settings and thresholds explicit."""

from pathlib import Path
import argparse
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "results"
CUTS = [0.2, 0.35, 0.5]
REFERENCE = ["d10", "binary32"]
KEYS = "data seed model wire t inclusive".split()


def read(name):
    return pd.read_csv(OUT / name, float_precision="round_trip")


def with_outcomes(p):
    # For each group the expected number of detected records is hypergeometric.
    hit = p.h + p.a * p.F / p.S.clip(lower=1)
    rem = (p.B - p.c - p.a) * (p.D - hit) / (p.N - p.c - p.a)
    p = p.assign(expected=hit + rem, success=(p.P >= 0.95))
    assert (p.expected >= p.P - 1e-10).all()
    assert (p.expected <= np.minimum(p.D, p.B) + 1e-10).all()
    return p


def summary(a, p, ref=False):
    if ref:
        a = a[a.wire.isin(REFERENCE)]
        p = p[p.wire.isin(REFERENCE)]
    # One row of a counts one model fit/setting/cutoff/operator.
    m = a.assign(affected=a.D.gt(0), removed=a.D - a.added)
    all_rows = []
    for keys in [
        ["model", "wire", "t"],
        ["model", "data", "t"],
        ["model", "t"],
        ["data", "t"],
        ["wire", "t"],
        ["t"],
    ]:
        x = (
            m.groupby(keys + ["inclusive"])
            .agg(
                comparisons=("D", "size"),
                affected=("affected", "sum"),
                N=("N", "sum"),
                changed=("D", "sum"),
                added=("added", "sum"),
                removed=("removed", "sum"),
                ties=("ties", "sum"),
                outsideBoth=("outsideBoth", "sum"),
            )
            .reset_index()
        )
        all_rows.append(x)
    totals = pd.concat(all_rows, ignore_index=True).fillna("All")
    totals["per1000"] = 1000 * totals.changed / totals.N
    out = []
    for keys in [[], ["model"], ["wire"], ["model", "wire"], ["data"]]:
        for level in ["separate", "pooled"]:
            groups = (
                keys
                + (["t"] if level == "separate" else [])
                + ["inclusive", "rule", "B"]
            )
            x = (
                p.groupby(groups)
                .agg(
                    affected=("D", "size"),
                    reached=("success", "sum"),
                    meanP=("P", "mean"),
                    minP=("P", "min"),
                    totalD=("D", "sum"),
                    expected_found=("expected", "sum"),
                )
                .reset_index()
            )
            out.append(x)
    detection = pd.concat(out, ignore_index=True).fillna("All")
    detection["proportion"] = detection.reached / detection.affected
    suffix = "reference" if ref else "all"
    totals.to_csv(OUT / f"counts_{suffix}.csv", index=False)
    detection.to_csv(OUT / f"detection_{suffix}.csv.gz", index=False)


def report(quick):
    a = read("alerts.csv")
    a = a[a.t.isin(CUTS)].copy()
    p = read("policies.csv.gz")
    if not quick:
        from ensemble_check import probabilities

        extra = read("components.csv.gz")
        eligible = a[(a.D > 0) & (a.inclusive == 0)][KEYS + ["N", "D"]]
        assert not extra.duplicated(KEYS + ["rule", "B"]).any()
        assert len(extra) == 6 * len(eligible)
        assert set(extra.B) == {5, 50} and set(extra.rule) == {
            "rank_near",
            "near_only",
            "sum_only",
        }
        assert len(extra.merge(eligible, on=KEYS + ["N", "D"])) == len(extra)
        print(
            "Maximum absolute probability error for component checks",
            probabilities(extra),
        )
        p = pd.concat([p, extra], ignore_index=True)
        assert len(a) == 360 * 8 * 6
    p = with_outcomes(p)
    summary(a, p)
    summary(a, p, True)
    ids = p[(p.inclusive == 0) & (p.B.isin([5, 50]))].pivot(
        index=KEYS + ["D", "B"], columns="rule", values="P"
    )
    ids[ids["aggregate"] < 0.95].to_csv(OUT / "below_target.csv")
    counts = a[a.inclusive.eq(0) & a.t.eq(0.5)]
    print("Primary comparison counts")
    print(
        counts.groupby(["model", "wire"]).agg(
            fits=("D", "size"),
            affected=("D", lambda z: z.gt(0).sum()),
            changes=("D", "sum"),
            added=("added", "sum"),
        )
    )
    print("Comparisons reaching target at 0.50")
    z = p[(p.inclusive == 0) & (p.t == 0.5) & (p.B.isin([5, 50]))]
    print(z.groupby(["B", "rule", "model"]).success.sum().unstack())
    print("Overall results")
    for keep in [False, True]:
        x = a if not keep else a[a.wire.isin(REFERENCE)]
        q = p if not keep else p[p.wire.isin(REFERENCE)]
        for prim in [True, False]:
            c = x[(x.inclusive == 0) & (x.t.eq(0.5) | (not prim))]
            r = q[(q.inclusive == 0) & (q.t.eq(0.5) | (not prim)) & q.B.isin([5, 50])]
            print(
                "Reference only",
                keep,
                "Primary only",
                prim,
                "Comparisons",
                len(c),
                "Affected",
                int((c.D > 0).sum()),
                "Changes",
                int(c.D.sum()),
            )
            print(r.groupby(["rule", "B"]).success.sum().unstack().T.to_string())


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--quick",
        action="store_true",
        help="Provisional summary before component checks",
    )
    report(ap.parse_args().quick)
