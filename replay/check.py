"""Independent checks of summary claims and hypergeometric calculations."""

from pathlib import Path
from hashlib import sha256
import math
import csv
import numpy as np
import pandas as pd
from zipfile import ZipFile
from scores import read_scores
from evidence import BASE, WIRES, NEW, T
from evaluate import MODES, BUDGETS


def equations(row):
    for mode in MODES + (["literal"] if row.wire == "jp10" else []):
        for b in BUDGETS:
            prefix = f"{mode}_{b}_"
            if not row.D:
                assert math.isnan(getattr(row, prefix + "P"))
                continue
            c, h = [int(getattr(row, prefix + v)) for v in "ch"]
            m = row.N - c
            p = 1 if h else 1 - math.comb(m - row.D, b - c) / math.comb(m, b - c)
            e = h + (b - c) * (row.D - h) / m
            assert abs(getattr(row, prefix + "P") - p) < 1e-12
            assert abs(getattr(row, prefix + "E") - e) < 1e-12


def check():
    for line in (BASE / "selection.sha256").read_text().splitlines():
        want, file = line.split()
        assert want == sha256((BASE.parent / file).read_bytes()).hexdigest()
    out = BASE / "results"
    d = pd.read_csv(out / "comparisons.csv.gz")
    assert (
        len(d) == 19800
        and not d.duplicated(["data", "seed", "model", "wire", "t"]).any()
    )
    for r in d.itertuples():
        equations(r)
    e = d[d.model.isin(["RF", "GB", "HB"])]
    assert len(e) == 14040
    for v in [e, d[~d.index.isin(e.index)]]:
        assert (
            v.groupby(["wire", "t"]).N.sum()
            == (2934000 if len(v) == 14040 else 1956000)
        ).all()
    legacy = pd.read_csv(BASE.parent / "ensembles/results/alerts.csv")
    ids = ["data", "seed", "model", "wire", "t"]
    cols = ["D", "added", "N", "input", "input_tp", "outside", "flags"]
    old = legacy[(legacy.inclusive == 0) & legacy.t.isin(T)].rename(
        columns=dict(
            replayD="input", replayTP="input_tp", outsideNear="outside", nearN="flags"
        )
    )
    pd.testing.assert_frame_equal(
        old.set_index(ids)[cols].sort_index(),
        e[e.wire.isin(WIRES)].set_index(ids)[cols].sort_index(),
        check_dtype=False,
    )
    p = e[e.t == 0.50]
    ref = p[p.wire.isin(["d10", "binary32"])]
    stress = p[p.wire.isin(WIRES) & ~p.wire.isin(["d10", "binary32"])]
    assert ((p.D == p.joint) & (p.joint == p.joint_tp)).all()
    for s, want in [
        (ref, (113, 1098, 105, 57, 48)),
        (stress, (674, 6945, 650, 354, 304)),
    ]:
        assert (
            sum(s.D > 0),
            s.D.sum(),
            *(sum(s[k + "_5_P"] >= 0.95) for k in ["source", "closest", "quota"]),
        ) == want
        assert (s.loc[s.D > 0, "joint_5_h"] > 0).all()
    a = e[(e.t == 0.20) & (e.wire == "binary32")]
    assert (a.D.sum(), a.joint.sum(), a.roundjoint.sum(), a.roundjoint_tp.sum()) == (
        46,
        2,
        46,
        46,
    )
    q = e[e.wire.isin(NEW)]
    assert (
        (q.D == q.input_tp).all()
        and (q.input == q.D).all()
        and (q.D == q.joint_tp).all()
        and (q.joint == q.D).all()
    )
    assert not q[
        (q.wire == "jpdirect")
        | ((q.wire == "tl64") & (q.model == "HB"))
        | ((q.wire == "tl32") & (q.model != "HB"))
    ].D.any()
    rows = pd.read_csv(out / "residuals.csv")
    assert len(rows) == 4680 and rows.joint_max_error.max() < 6.57e-7
    tp = pd.read_csv(out / "treelite_manifest.csv")
    jp = pd.read_csv(out / "jpmml_manifest.csv")
    assert (
        len(tp) == len(jp) == 360
        and tp.splits.sum() == 2063270
        and tp.shifted.sum() == 0
    )
    assert (tp.changed_leaf_values == 0).all()
    assert np.array_equal(
        jp.model_sha256,
        pd.read_csv(BASE.parent / "ensembles/results/fit_hashes.csv")
        .sort_values("key")
        .pmml,
    )
    with ZipFile(BASE / "scores.zip") as z:
        nc = 0
        for k in tp.key:
            if k.endswith("RF"):
                v = read_scores(z, k)
                p, q = v["native"], v["binary32"]
                m = (p > 0.2) != (q > 0.2)
                nc += m.sum()
                assert (p[m] == 0.20).all() and (
                    q[m] == float(np.nextafter(np.float32(0.20), np.float32(1)))
                ).all()
            if k == "Diabetes_2028_RF":
                v = read_scores(z, k)
                p, q = v["native"], v["d10"]
                idx = np.flatnonzero((p > 0.5) != (q > 0.5))
                i = idx[np.argmax(abs(p[idx] - q[idx]))]
                assert (
                    abs(v["jp10"][i] - p[i]) < 1e-14
                    and abs(v["tl32"][i] - p[i]) < 1e-14
                )
                assert abs(v["tl64"][i] - q[i]) < 1e-14
        assert nc == 44
    print(
        "Validated the selection lock, all 19,800 comparisons, controls and probability calculations."
    )


if __name__ == "__main__":
    check()
