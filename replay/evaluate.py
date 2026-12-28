"""Recalculate exact finite-sample detection probabilities from archived masks."""

import argparse, io, math
import pandas as pd
from evidence import BASE, ZipFile, WIRES, NEW, T, FIELDS, Path, np
from ranking import rank
from concurrent.futures import ProcessPoolExecutor

MODES = [
    "source",
    "split",
    "joint",
    "input_all",
    "joint_all",
    "closest",
    "quota",
    "random",
]
BUDGETS = (5, 50)


def prob(n, D, B, c, h):
    left = n - c
    r = B - c
    assert 0 <= h <= D and 0 <= D - h <= left and 0 <= r <= left
    P = (
        1.0
        if h or r > left - D
        else 1.0 - math.prod(1.0 - D / (left - i) for i in range(r))
    )
    E = h + r * (D - h) / left
    return P, E


def compute(arg):
    name, body = arg
    data, seed, model = Path(name).stem.split("_")
    with np.load(io.BytesIO(body)) as z:
        p, archive = z["p"], z["masks"]
    n = len(p)
    cart = model in ("Tree", "Leaf20")
    rows = []
    for j, t in enumerate(T):
        before = p > t
        for i, k in enumerate(WIRES + ([] if cart else NEW)):
            m = np.unpackbits(archive[i, j], axis=-1, count=n).astype(bool)
            flags, sim, split, joint, rj, acc, changed = m
            D = int(changed.sum())
            row = dict(
                data=data,
                seed=int(seed),
                model=model,
                wire=k,
                t=t,
                N=n,
                D=D,
                added=int((changed & ~before).sum()),
                flags=int(flags.sum()),
                outside=int((changed & ~flags).sum()),
                neither=int((changed & ~sim & ~split).sum()),
                both=int((changed & sim & split).sum()),
                joint_only=int((changed & ~sim & ~split & joint).sum()),
                cancel=int(((sim | split) & ~joint).sum()),
            )
            for field, mask in zip(
                ["input", "split", "joint", "roundjoint", "sum32"], m[1:6]
            ):
                row[field] = int(mask.sum())
                row[field + "_tp"] = int((changed & mask).sum())
            if D:
                # Boolean decisions encoded as 0/1 reproduce exactly the comparison to t.
                # Neither q nor the changed mask is passed to rank().
                trace = {"native": p, "near_" + k: flags}
                for field, a in [
                    ("sim", sim),
                    ("split", split),
                    ("joint", joint),
                    ("sum32", acc),
                ]:
                    trace[field + "_" + k] = before ^ a
                if k == "jp10":
                    h = np.unpackbits(
                        archive[WIRES.index("d10"), j], axis=-1, count=n
                    ).astype(bool)
                    trace.update(
                        near_d10=h[0], sim_d10=before ^ h[1], sum32_d10=before ^ h[5]
                    )
                for mode in MODES + (["literal"] if k == "jp10" else []):
                    if mode == "literal":
                        order = rank(trace, t, "d10", "source")
                    else:
                        order = rank(
                            trace, t, k, "closest" if mode == "quota" else mode
                        )
                    assert len(order) == len(np.unique(order))
                    for B in BUDGETS:
                        first = order[: B if mode == "closest" else 4 * B // 5]
                        c, h = len(first), int(changed[first].sum())
                        P, E = prob(n, D, B, c, h)
                        for f, v in zip("chPE", (c, h, P, E)):
                            row[f"{mode}_{B}_{f}"] = v
            rows.append(row)
    return rows


def summary(df):
    allrows = []
    for kind, subset in df.groupby(df.model.isin(["Tree", "Leaf20"])):
        group = "CART" if kind else "ensemble"
        for model in ["All"] + sorted(subset.model.unique()):
            sub = subset if model == "All" else subset[subset.model == model]
            for t, v in sub.groupby("t"):
                for label, w in list(v.groupby("wire")) + [
                    ("ref", v[v.wire.isin(["d10", "binary32"])]),
                    (
                        "stress",
                        v[v.wire.isin(WIRES) & ~v.wire.isin(["d10", "binary32"])],
                    ),
                    ("old", v[v.wire.isin(WIRES)]),
                ]:
                    row = dict(
                        group=group,
                        model=model,
                        t=t,
                        wire=label,
                        n=len(w),
                        affected=int(w.D.gt(0).sum()),
                        fits=w[w.D > 0]
                        .drop_duplicates(["data", "seed", "model"])
                        .shape[0],
                    )
                    for col in w.columns[5:]:
                        if col.endswith(("_c", "_h")):
                            continue
                        if col.endswith("_P"):
                            row[col] = int((w[col] >= 0.95).sum())
                        elif col.endswith("_E"):
                            row[col] = w[col].sum()
                        else:
                            row[col] = int(w[col].sum())
                    allrows.append(row)
    return pd.DataFrame(allrows)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--archive", type=Path, default=BASE / "decisions.zip")
    ap.add_argument("--out", type=Path, default=BASE / "results")
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--check", action="store_true")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    with ZipFile(args.archive) as z, ProcessPoolExecutor(args.workers) as pool:
        jobs = ((n, z.read(n)) for n in sorted(z.namelist()))
        vals = []
        for i, w in enumerate(pool.map(compute, jobs)):
            vals.extend(w)
            if i % 60 == 59:
                print("Evaluated", i + 1, flush=True)
    d = pd.DataFrame(vals)
    a = summary(d)
    for frame, file in [(d, "comparisons.csv.gz"), (a, "summary.csv")]:
        if args.check:
            pd.testing.assert_frame_equal(
                frame,
                pd.read_csv(args.out / file),
                check_dtype=False,
                rtol=1e-12,
                atol=1e-12,
            )
        else:
            frame.to_csv(args.out / file, index=False)
    print(
        a[(a.model == "All") & (a.t == 0.5)][
            "group wire n affected D input input_tp split split_tp joint joint_tp source_5_P joint_5_P closest_5_P".split()
        ].to_string(index=False)
    )
