"""Rebuild auxiliary single-tree tables and counts from the released CSV files."""

from pathlib import Path
import pandas as pd

root = Path(__file__).resolve().parent / "results"


def read(name):
    return pd.read_csv(root / name, float_precision="round_trip")


def main():
    alerts = read("alerts.csv")
    z = alerts[(alerts.t == 0.50) & (alerts.inclusive == 0)].copy()
    z["affected"] = z.D > 0
    z["removed"] = z.D - z.added
    wires = ["d4", "d6", "d8", "d10", "d12", "d15", "binary32", "half"]
    t1 = (
        z.groupby("wire")[["affected", "added", "removed", "outsideOld", "outsideNew"]]
        .sum()
        .loc[wires]
    )
    print("Single CARTs at the strict cutoff of 0.50")
    print(t1.to_string())
    assert z.groupby("wire").N.sum().eq(1956000).all()
    print("Affected trees, strict rule")
    for cutoffs in [[0.5], [0.20, 0.35, 0.50]]:
        a = alerts[(alerts.D > 0) & (alerts.inclusive == 0) & alerts.t.isin(cutoffs)]
        print(
            cutoffs,
            len(a),
            "comparisons involving",
            len(a.drop_duplicates(["data", "seed", "model"])),
            "trees",
        )
    table = read("policies.csv.gz")
    table["reached"] = table.P >= 0.95
    strict = table[table.inclusive == 0]
    t2 = strict.groupby(["rule", "B"]).reached.sum().unstack()
    print("Single CARTs at all three strict cutoffs")
    print(t2[[5, 10, 20, 50]].to_string())
    a = table[
        (table.rule.isin(["aware", "scaled", "round_tie"])) & (table.B.isin([5, 50]))
    ]
    for frame, label in [(a[a.t == 0.5], "Primary cutoff"), (a, "Three cutoffs")]:
        print(label)
        print(
            frame.groupby(["rule", "inclusive", "B"])
            .reached.agg(["size", "sum"])
            .to_string()
        )
    print("ONNX output rounding at two cutoffs")
    x = alerts[alerts.wire.eq("binary32")]
    assert x.D.eq(x.ties).all()
    print(
        x[x.t.isin([0.2, 0.35])]
        .groupby(["t", "inclusive"])[["D", "added"]]
        .sum()
        .to_string()
    )
    probes = read("probes.csv")
    print("Single splits")
    print(probes.groupby("changed")[["old_flag", "new_flag"]].sum().to_string())
    print("Split movement")
    print(
        read("thresholds.csv")
        .groupby("engine")
        .agg({"nodes": "sum", "above1": "sum", "above15": "sum", "max_gap": "max"})
    )
    trials = read("service.csv")
    trials["found"] = trials.changed > 0
    print("Service trials with at least one affected test record")
    print(
        trials[trials.D > 0]
        .groupby("rule")
        .agg({"found": "sum", "changed": "sum", "budget": "sum"})
    )
    print("Median times, milliseconds")
    print(trials[trials.rule == "aware"].filter(regex="_ms$").median())


if __name__ == "__main__":
    main()
