"""Recheck aggregate results without fitting any model or downloading patient data.

The ordered score bands retain every comparison to the 19 tested cutoffs,
including exact equality. Run with --build only after fitting to regenerate
these band counts from the raw pairs. Otherwise use the saved public tables.
"""

import numpy as np
import pandas as pd
from pathlib import Path
import csv, gzip, argparse, json, hashlib
from ensemble_check import check_plans, probabilities

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "results"
FIT = ROOT / "cache" / "fitted"
KEY = ["data", "seed", "model", "wire"]
T = np.arange(1, 20) / 20
FILE = OUT / "paired_bands.csv.gz"


def bands(x):
    # Odd values 1..37 denote exact equality with cutoffs .05.. .95.
    # Even values 0..38 represent the 20 open intervals between and beyond them.
    return np.searchsorted(T, x, "left") + np.searchsorted(T, x, "right")


def build():
    names = sorted(FIT.glob("*.npz"))
    assert len(names) == 360
    ids = []
    with gzip.open(FILE, "wt", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(KEY + ["native_band", "export_band", "rows"])
        for path in names:
            meta = json.loads(path.with_suffix(".json").read_text())
            for engine in ["pmml", "onnx"]:
                assert (
                    hashlib.sha256(
                        path.with_suffix("." + engine).read_bytes()
                    ).hexdigest()
                    == meta[engine]
                )
            b = path.with_suffix(".joblib").read_bytes()
            assert b"1.8.0" in b[b.index(b"_sklearn_version") :][:45]
            ids.append(
                dict(
                    **meta, paired_sha256=hashlib.sha256(path.read_bytes()).hexdigest()
                )
            )
            with np.load(path) as a:
                pre = bands(a["native"])
                for w in a.files:
                    if w == "native":
                        continue
                    tab = np.bincount(pre * 39 + bands(a[w]))
                    for v in np.flatnonzero(tab):
                        writer.writerow(
                            [*path.stem.split("_"), w, v // 39, v % 39, tab[v]]
                        )
    pd.DataFrame(ids).to_csv(OUT / "fit_hashes.csv", index=False)


def audit():
    a = pd.read_csv(OUT / "alerts.csv")
    book = pd.read_csv(FILE)
    assert not book.duplicated(KEY + ["native_band", "export_band"]).any()
    assert (book.rows > 0).all()
    assert len(a) == 360 * 8 * 19 * 2
    l = book.native_band.to_numpy()
    r = book.export_band.to_numpy()
    grp = book.groupby(KEY, sort=True)
    ids = grp.ngroup().to_numpy()
    assert grp.ngroups == 2880
    idx = grp.size().index
    x = book.rows.to_numpy()

    def tally(b):
        return np.bincount(ids, weights=x * b, minlength=len(idx)).astype(np.int64)

    for j, t in enumerate(T):
        cutoff = 2 * j + 1
        for inc in (0, 1):
            before = l > cutoff - inc
            after = r > cutoff - inc
            z = before != after
            values = np.c_[
                tally(True), tally(z), tally(after & z), tally((l == cutoff) & z)
            ]
            rec = (
                a[(a.t == t) & (a.inclusive == inc)]
                .set_index(KEY, verify_integrity=True)
                .loc[idx]
            )
            np.testing.assert_array_equal(
                values, rec[["N", "D", "added", "ties"]].to_numpy()
            )
    print("All 109,440 alert comparisons agree with the joint score bands.")
    check_plans(a)
    comp = pd.read_csv(OUT / "components.csv.gz", float_precision="round_trip")
    cart = pd.read_csv(OUT / "cart_checks.csv", float_precision="round_trip")
    assert len(cart) == 2306 * 2 * 13
    for table in (comp, cart):
        assert probabilities(table) < 1e-12
    print("Checked the component and archived CART calculations.")
    http = pd.read_csv(OUT / "http.csv")
    ref = a[(a.wire == "binary32") & (a.t == 0.20) & (a.inclusive == 0)]
    assert len(http) == 2160 and not http.duplicated(KEY[:3] + ["rule"]).any()
    assert (
        (http.admitted == 50) & (http.excess_status == 429) & (http.rejected == 1)
    ).all()
    assert http.changed.between(0, http[["D", "budget"]].min(axis=1)).all()
    assert len(http.merge(ref, on=KEY[:3] + ["N", "D"], validate="many_to_one")) == 2160
    print("All 2,160 HTTP trials agree with the reference denominators.")
    s = pd.read_csv(OUT / "splits.csv")
    assert len(s) == 720 and not s.duplicated(KEY[:3] + ["engine"]).any()
    assert (s.groupby(KEY[:3]).nodes.nunique() == 1).all()
    print("Matched node counts for all 360 pairs of exported files.")


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Enable assertions")
    ap = argparse.ArgumentParser()
    ap.add_argument("--build", action="store_true")
    args = ap.parse_args()
    if args.build:
        build()
    audit()
