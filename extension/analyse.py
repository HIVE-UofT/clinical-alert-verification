"""Offline evaluation. Only the last stage uses observations from PyTorch."""

import argparse
import io
import sys
from hashlib import sha256
from pathlib import Path
from bundles import entries
import pandas as pd
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "replay"))
from evaluate import MODES, BUDGETS, T, prob, rank


def priorities(z, t, wire):
    trace = {"native": z["p"]}
    for key, field in [
        ("near", "near"),
        ("sim", "sim"),
        ("split", "split"),
        ("joint", "joint"),
        ("sum32", "accum"),
    ]:
        trace[key + "_" + wire] = z[field]
    return {m: rank(trace, t, wire, "closest" if m == "quota" else m) for m in MODES}


def analyse(key, z, t):
    plans = {w: priorities(z, t, w) for w in ("torch32", "binary32")}
    data, seed, family = key.split("_")
    p = z["p"]
    before = p > t
    n = len(p)
    observed = (z["q"].astype(float) > t) != before
    d = int(observed.sum())
    out = dict(
        data=data,
        seed=int(seed),
        model=family,
        t=t,
        N=n,
        D=d,
        added=int((observed & ~before).sum()),
        outside=int((observed & ~z["near"]).sum()),
    )
    a, b, c = [(z[k] > t) != before for k in ("sim", "split", "joint")]
    out.update(
        joint_only=int((observed & c & ~a & ~b).sum()),
        cancel=int(((a | b) & ~c).sum()),
        same_input_joint=int(np.array_equal(a, c)),
        input_joint_overlap=int((a & c).sum()),
    )
    for field, mask in [
        ("input", a),
        ("split", b),
        ("joint", c),
        ("roundjoint", (z["joint"].astype("f").astype(float) > t) != before),
    ]:
        out[field] = int(mask.sum())
        out[field + "_tp"] = int((mask & observed).sum())
    if d:
        for wire, plan in plans.items():
            for m, ordered in plan.items():
                assert len(ordered) == len(np.unique(ordered))
                for B in BUDGETS:
                    ids = ordered[: B if m == "closest" else 4 * B // 5]
                    c0, h = len(ids), int(observed[ids].sum())
                    P, E = prob(n, d, B, c0, h)
                    name = ("" if wire == "torch32" else "extra_") + m + "_" + str(B)
                    for k, v in zip("chPE", (c0, h, P, E)):
                        out[name + "_" + k] = v
    return out


def summarise(df):
    rows = []
    for t, cut in df.groupby("t"):
        for data, w in [("All", cut), *cut.groupby("data")]:
            for family, g in [("All", w), *w.groupby("model")]:
                r = dict(
                    data=data,
                    model=family,
                    t=t,
                    n=len(g),
                    affected=int((g.D > 0).sum()),
                )
                for k in g.columns[4:]:
                    if k.endswith("_P"):
                        r[k] = int((g[k] >= 0.95).sum())
                    elif k.endswith("_E"):
                        r[k] = g[k].sum()
                    elif not k.endswith(("_c", "_h")):
                        r[k] = int(g[k].sum())
                for B in BUDGETS:
                    for prefix in ("", "extra_"):
                        v = g[prefix + f"source_{B}_P"] >= 0.95
                        u = g[prefix + f"joint_{B}_P"] >= 0.95
                        r[prefix + f"gain_{B}"] = int((u & ~v).sum())
                        r[prefix + f"loss_{B}"] = int((v & ~u).sum())
                rows.append(r)
    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=HERE)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    folder = args.root / "results"
    mf = pd.read_csv(folder / "manifest.csv").set_index("key")
    native = pd.read_csv(HERE / "results/native_hashes.csv").set_index("key")
    assert len(mf) == 360 and mf.index.is_unique
    rows = []
    for k, raw in entries(args.root, mf.index):
        with np.load(io.BytesIO(raw), allow_pickle=False) as data:
            z = dict(data)
        for key, col in [("p", "native"), ("cuts", "cuts"), ("q", "target")]:
            assert sha256(z[key].tobytes()).hexdigest() == mf.at[k, col]
        for col in ["matrix", "native"]:
            assert native.at[k, col] == mf.at[k, col]
        assert len(z["q"]) == native.at[k, "N"] == len(z["p"])
        rows.extend(analyse(k, z, t) for t in T)
    df = pd.DataFrame(rows).sort_values(
        ["data", "seed", "model", "t"], ignore_index=True
    )
    stats = summarise(df)
    for data, name in [(df, "comparisons.csv.gz"), (stats, "summary.csv")]:
        if args.check:
            pd.testing.assert_frame_equal(
                data,
                pd.read_csv(folder / name),
                check_dtype=False,
                rtol=1e-12,
                atol=1e-12,
            )
        else:
            data.to_csv(folder / name, index=False)
    print(
        stats.loc[
            (stats.data == "All") & (stats.model == "All"),
            "t affected D input input_tp split split_tp joint joint_tp source_5_P joint_5_P gain_5 loss_5 closest_5_P".split(),
        ].to_string(index=False)
    )


if __name__ == "__main__":
    main()
