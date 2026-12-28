"""Partition observed alert changes by agreement of the two separate replays."""

import os
import io
from pathlib import Path
import sys
from zipfile import ZipFile

import numpy as np
import pandas as pd

BASE = Path(__file__).resolve().parent
REPLAY = BASE.parent / "replay"
sys.path.insert(0, str(REPLAY))
from evidence import FIELDS, NEW, T, WIRES
from evaluate import BUDGETS, prob
from ranking import rank


def partition(name, raw):
    data, seed, model = Path(name).stem.split("_")
    with np.load(io.BytesIO(raw)) as arrays:
        p, masks = arrays["p"], arrays["masks"]
    wires = WIRES if model in ("Tree", "Leaf20") else WIRES + NEW
    for i, wire in enumerate(wires):
        for j, t in enumerate(T):
            unpacked = np.unpackbits(masks[i, j], axis=-1, count=len(p)).astype(bool)
            m = dict(zip(FIELDS, unpacked, strict=True))
            a, b, joint, change = m["sim"], m["split"], m["joint"], m["q"]
            neither = change & ~a & ~b
            row = dict(
                data=data,
                seed=int(seed),
                model=model,
                wire=wire,
                t=t,
                N=len(p),
                D=int(change.sum()),
                input=int(a.sum()),
                split=int(b.sum()),
                joint=int(joint.sum()),
                input_tp=int((change & a).sum()),
                split_tp=int((change & b).sum()),
                joint_tp=int((change & joint).sum()),
                both=int((change & a & b).sum()),
                neither=int(neither.sum()),
                joint_only=int((neither & joint).sum()),
            )
            # A missed crossing can still reach the priority list via a near-split flag.
            if row["D"] and row["neither"] == row["D"]:
                trace = {"native": p, f"near_{wire}": m["near"]}
                for field in ("sim", "joint", "sum32"):
                    trace[f"{field}_{wire}"] = (p > t) ^ m[field]
                for policy in ("source", "joint"):
                    queue = rank(trace, t, wire, policy)
                    for budget in BUDGETS:
                        selected = queue[: 4 * budget // 5]
                        h = int(change[selected].sum())
                        P, _ = prob(len(p), row["D"], budget, len(selected), h)
                        row[f"{policy}_{budget}_h"] = h
                        row[f"{policy}_{budget}_P"] = P
                        if wire == "d10" and policy == "source":
                            assert not (change[selected] & ~m["near"][selected]).any()
            yield row


def load_checked():
    keys = ["data", "seed", "model", "wire", "t"]
    with ZipFile(Path(os.environ["BASE_RUN"]) / "replay/decisions.zip") as archive:
        records = [
            row
            for name in archive.namelist()
            for row in partition(name, archive.read(name))
        ]
    observed = pd.DataFrame(records).set_index(keys).sort_index()
    ref = (
        pd.read_csv(REPLAY / "results/comparisons.csv.gz").set_index(keys).sort_index()
    )
    pd.testing.assert_index_equal(observed.index, ref.index)
    for column in observed:
        valid = observed[column].notna()
        np.testing.assert_allclose(
            observed.loc[valid, column], ref.loc[valid, column], rtol=1e-12, atol=1e-12
        )
    return ref.reset_index()


def summarize(frame):
    frame["group"] = np.where(frame.model.isin(["Tree", "Leaf20"]), "CART", "ensemble")
    for (group, wire, t), block in frame.groupby(["group", "wire", "t"]):
        for model, r in [("All", block), *block.groupby("model")]:
            missed = r[(r.D > 0) & (r.neither == r.D)]
            assert ((r.input_tp + r.split_tp - r.both + r.neither) == r.D).all()
            row = dict(
                group=group,
                wire=wire,
                t=t,
                model=model,
                fits=len(r),
                affected=(r.D > 0).sum(),
                changes=r.D.sum(),
                input_only=(r.input_tp - r.both).sum(),
                split_only=(r.split_tp - r.both).sum(),
                both=r.both.sum(),
                neither=r.neither.sum(),
                joint_in_neither=r.joint_only.sum(),
                joint_in_all=r.joint_tp.sum(),
                fits_with_any_neither=(r.neither > 0).sum(),
                fits_with_all_neither=len(missed),
                changes_in_all_neither_fits=missed.D.sum(),
            )
            for budget in BUDGETS:
                for label, policy in (("input", "source"), ("joint", "joint")):
                    col = f"{policy}_{budget}_P"
                    row[f"{label}_pass_{budget}"] = r[col].ge(0.95).sum()
                    row[f"{label}_pass_{budget}_all_neither"] = (
                        missed[col].ge(0.95).sum()
                    )
            yield row


if __name__ == "__main__":
    result = pd.DataFrame(summarize(load_checked()))
    output = Path(os.environ["BASE_RUN"]) / "hummingbird/results/decomposition.csv"
    output.parent.mkdir(exist_ok=True)
    result.to_csv(output, index=False)
    print(
        result.query(
            "group == 'ensemble' and wire == 'd10' and model == 'All'"
        ).to_string(index=False)
    )
