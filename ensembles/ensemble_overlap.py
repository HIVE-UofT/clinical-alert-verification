"""Post hoc count of distinct affected source rows. No record keys are saved."""

from pathlib import Path
import argparse, hashlib, time
import numpy as np, pandas as pd

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "results"
SETTINGS = ("d4", "d6", "d8", "d10", "d12", "d15", "binary32", "half")
MODELS = ("RF", "GB", "HB")
GROUPS = {
    "PMML10": ("d10",),
    "ONNX32": ("binary32",),
    "Reference": ("d10", "binary32"),
    "All": SETTINGS,
}


def prepare():
    from prep import load
    from sklearn.model_selection import train_test_split
    from sklearn.impute import SimpleImputer
    from sklearn.preprocessing import StandardScaler

    reference = pd.read_csv(ROOT / "reference_hashes.csv").set_index(["data", "seed"])
    test = {}
    size = {}
    for d in ["Breast", "Heart", "Diabetes", "Support"]:
        x, y = load(d)
        size[d] = len(y)
        for seed in range(2028, 2058):
            tr, te = train_test_split(
                np.arange(len(y)), test_size=0.4, random_state=seed, stratify=y
            )
            u = SimpleImputer(strategy="median").fit(x.iloc[tr]).transform(x)
            z = StandardScaler().fit(u[tr]).transform(u[te])
            assert (
                hashlib.sha256(z.tobytes()).hexdigest()
                == reference.loc[(d, seed), "matrix"]
            )
            test[d, seed] = te
    return test, size


def collect(follow):
    test, size = prepare()
    tallies = {
        (d, m, g): np.zeros((4, n), np.int32)
        for d, n in size.items()
        for m in (*MODELS, "All")
        for g in GROUPS
    }
    pending = set((d, s, m) for d, s in test for m in MODELS)
    while pending:
        ready = [
            k
            for k in pending
            if (ROOT / "cache" / "fitted" / ("%s_%s_%s.npz" % k)).exists()
        ]
        if not ready:
            if not follow:
                raise RuntimeError("All 360 fits are required")
            time.sleep(3)
            continue
        for d, s, m in ready:
            te = test[d, s]
            with np.load(ROOT / "cache" / "fitted" / f"{d}_{s}_{m}.npz") as archive:
                p = archive["native"] > 0.5
                changes = {w: (archive[w] > 0.5) != p for w in SETTINGS}
            for group, wires in GROUPS.items():
                freq = np.sum([changes[w] for w in wires], axis=0)
                for k in (m, "All"):
                    acc = tallies[d, k, group]
                    acc[0, te] += len(wires)
                    acc[1, te] += freq
                    acc[2, te] += freq * (~p)
                    acc[3, te] += freq * p
            pending.remove((d, s, m))
    rows = []
    for (d, m, group), v in tallies.items():
        seen, count, added, lost = v
        assert np.array_equal(count, added + lost) and (seen >= count).all()
        rows.append(
            [
                d,
                m,
                group,
                len(seen),
                np.count_nonzero(seen),
                seen.sum(),
                np.count_nonzero(count),
                count.sum(),
                np.count_nonzero(added),
                np.count_nonzero(lost),
                np.count_nonzero((added > 0) & (lost > 0)),
                np.count_nonzero(count > 1),
                count.max(),
            ]
        )
    tab = pd.DataFrame(
        rows,
        columns="data model settings cohort_size unique_tested total_tests unique_changed changes unique_added unique_lost both_directions changed_more_than_once max_changes_per_record".split(),
    )
    tab.to_csv(OUT / "overlap.csv", index=False)
    print(tab[tab.model.eq("All")].to_string(index=False), flush=True)


def check():
    tab = pd.read_csv(OUT / "overlap.csv")
    a = pd.read_csv(OUT / "alerts.csv")
    for r in tab.itertuples():
        v = a[
            (a.data == r.data)
            & (a.inclusive == 0)
            & (a.t == 0.50)
            & a.wire.isin(GROUPS[r.settings])
        ]
        if r.model != "All":
            v = v[v.model == r.model]
        assert (r.total_tests, r.changes) == (v.N.sum(), v.D.sum())
        assert r.unique_changed == r.unique_added + r.unique_lost - r.both_directions
    print("Confirmed the denominators and changes for all 64 overlap summaries.")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--follow", action="store_true")
    ap.add_argument("--check", action="store_true")
    args = ap.parse_args()
    if args.check:
        check()
    else:
        collect(args.follow)
