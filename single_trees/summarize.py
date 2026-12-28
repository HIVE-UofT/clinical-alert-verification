"""Tables and small plotting files derived from complete single-tree results."""

import pandas as pd
from pathlib import Path

f = Path(__file__).resolve().parent / "results"
p = pd.read_csv(f / "policies.csv.gz", float_precision="round_trip")
p["win"] = p.P >= 0.95
p["stage"] = p.data.map(lambda s: "SUPPORT2" if s == "Support" else "First three")
g = (
    p.groupby(["stage", "wire", "t", "inclusive", "B", "rule"])
    .agg(
        affected=("D", "size"),
        reached=("win", "sum"),
        minimum=("P", "min"),
        mean=("P", "mean"),
    )
    .reset_index()
)
g.to_csv(f / "detection.csv", index=False)
q = p.query("inclusive==0")
q.groupby(["rule", "B"]).agg(
    affected=("D", "size"),
    reached=("win", "sum"),
    minP=("P", "min"),
    meanP=("P", "mean"),
).reset_index().to_csv(f / "budgets.csv", index=False)
a = pd.read_csv(f / "alerts.csv")
a["affected"] = a.D > 0
a.groupby(["wire", "t", "inclusive"]).sum(numeric_only=True).drop(
    columns=["seed"]
).reset_index().to_csv(f / "cutoffs.csv", index=False)
r = pd.read_csv(f / "service.csv")
r["hit"] = r.changed > 0
r[r.D > 0].groupby("rule").agg(
    affected=("D", "size"),
    hits=("hit", "sum"),
    changes=("changed", "sum"),
    available=("D", "sum"),
    median=("changed", "median"),
).reset_index().to_csv(f / "yield.csv", index=False)
print(
    (
        q[q.B == 50]
        .groupby(["wire", "rule"])
        .win.sum()
        .unstack()[["random", "gini", "combined", "round_tie", "aware"]]
    )
)
print(pd.read_csv(f / "yield.csv"))
