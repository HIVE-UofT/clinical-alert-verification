"""Check reported totals, follow-up calls, and the data supplied to R."""

from pathlib import Path
from hashlib import sha256
import io
import sys
import numpy as np
import pandas as pd
from bundles import entries

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / "replay"))
from ranking import rank

if not __debug__:
    raise RuntimeError("Run Python with assertions enabled")
for line in (HERE / "lock.sha256").read_text().splitlines():
    digest, path = line.split()
    assert sha256((ROOT / path).read_bytes()).hexdigest() == digest, path


def read(name):
    return pd.read_csv(HERE / "results" / name, float_precision="round_trip")


mf = read("manifest.csv").set_index("key")
assert len(mf) == mf.index.nunique() == 360
assert tuple(
    mf[["n", "splits", "moved", "nonnearest", "other_leaf", "out_of_range"]].sum()
) == (2934000, 2063270, 1246483, 0, 0, 0)
assert (
    not mf[mf.index.str.endswith("_HB")][["zero_splits", "zero_leaves"]]
    .to_numpy()
    .any()
)
rows = read("comparisons.csv.gz")
agg = read("summary.csv")
h = agg[(agg.data == "All") & (agg.model == "All")].set_index("t")
for t, truth in [
    (0.2, (86, 396, 43, 84, 86, 15, 392)),
    (0.35, (75, 192, 44, 73, 75, 26, 192)),
    (0.5, (40, 57, 27, 38, 40, 20, 57)),
]:
    r = h.loc[t]
    assert (
        tuple(
            r["affected D source_5_P split_5_P joint_5_P closest_5_P joint_tp".split()]
        )
        == truth
    )
    assert r.loss_5 == 0 and r.gain_5 == r.affected - r.source_5_P
    assert r.extra_joint_5_P == r.joint_5_P and r.extra_source_5_P == r.source_5_P
r = h.loc[0.5]
assert tuple(r["input_tp input split_tp split joint_tp joint added".split()]) == (
    1,
    1113,
    56,
    1050,
    57,
    57,
    26,
)
assert round(100 * r.joint_5_E / r.D, 1) == 79 and r.joint_all_5_E == r.D
assert rows[rows.t == 0.5].groupby("model").D.sum().to_dict() == {
    "RF": 47,
    "GB": 8,
    "HB": 2,
}
c = read("controls.csv")
miss = c[(c.t == 0.50) & (c.changes > 0) & (c.split_pass_5 == 0)]
assert sorted(zip(miss.split_candidates, miss.first_true_split_position)) == [
    (28, 16),
    (64, 0),
]
assert tuple(
    c[c.t == 0.2][["missed", "rounded_joint_fp", "rounded_joint_fn"]].sum()
) == (4, 42, 0)
b = read("call_summary.csv").set_index("key")
assert b.index.is_unique and set(b.index) == set(mf.index)
assert (b.queries == 5).all() and b.D.sum() == 57
assert b.unequal_calls.sum() == 0
for name in ["single", "five"]:
    assert b[name+"_shifted"].sum() == 49
    assert b[name+"_max_shift"].max() <= 1.2e-7
    assert b[name+"_crossed"].sum() == 0
    hits = b[name+"_found"]
    assert hits.sum() == 45 and (hits > 0).sum() == 40
d = (
    read("decomposition.csv")
    .query("group=='ensemble' and wire=='d10' and t==.50 and model=='All'")
    .iloc[0]
)
assert tuple(
    d[
        "input_only split_only both neither joint_in_neither fits_with_all_neither changes_in_all_neither_fits input_pass_5_all_neither".split()
    ]
) == (969, 59, 30, 38, 38, 12, 14, 10)
old = pd.read_csv(ROOT / "replay/results/summary.csv")
old = old.query("model=='All' and group=='ensemble' and t==.50").set_index("wire")
fig = pd.read_csv(ROOT / "figures/replay_summary.csv").set_index("wire")
assert list(fig.index) == [
    "d10",
    "binary32",
    "stress",
    "jp10",
    "tl64",
    "tl32",
    "tl16",
    "hummingbird",
]
for w, line in fig.iterrows():
    values = r if w == "hummingbird" else old.loc[w]
    for col, num in line.items():
        truth = values[col] if col in values else 100 * values[col + "_E"] / values.D
        np.testing.assert_allclose(num, truth, rtol=1e-12)
print(
    "Hummingbird totals, split counts, aggregate counts for 1,800 follow-up positions, decomposition and Figure 2 checked."
)
