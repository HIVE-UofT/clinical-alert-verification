"""Post hoc checks to separate the two changes to the previous sampling rule."""

import csv, gzip, argparse, time
import numpy as np
from ensemble_eval import CACHE, OUT, HEAD, SETTINGS, sample_probs
from ensemble_select import plans, order, EMPTY, exclude, first

PART = CACHE / "extra"


def calculate(name):
    path = CACHE / "fitted" / (name + ".npz")
    with np.load(path) as archive:
        a = dict(archive)
    with np.load(CACHE / "trace" / (name + ".npz")) as archive:
        tr = dict(archive)
    p = tr["native"]
    np.testing.assert_array_equal(p, a["native"])
    key = name.split("_")
    with (PART / f"{name}.csv").open("w", newline="") as stream:
        wr = csv.writer(stream)
        for t in (0.2, 0.35, 0.5):
            rank = order(abs(p - t))
            for w in SETTINGS:
                z = (p > t) != (a[w] > t)
                if not z.any():
                    continue
                base = plans(tr, t, w, False)["aware"][0]
                near = tr["near_" + w]
                remaining = exclude(near, base)
                extra = first(
                    (tr["sim_" + w] > t) != (p > t),
                    ((p.astype("f").astype(float) > t) != (p > t))
                    & (w in ("binary32", "half")),
                    ((tr["sum32_" + w] > t) != (p > t)) & (w in ("binary32", "half")),
                )
                rules = {
                    "rank_near": (np.r_[base, rank[remaining[rank]]], EMPTY),
                    "near_only": (rank[near[rank]], EMPTY),
                    "sum_only": (extra, np.flatnonzero(exclude(near, extra))),
                }
                for tag, scheme in rules.items():
                    for row in sample_probs(
                        (*key, w, t, 0), tag, scheme, z, int(z.sum())
                    ):
                        if row[7] in [5, 50]:
                            wr.writerow(row)
    (PART / f"{name}.done").touch()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--follow", action="store_true")
    args = parser.parse_args()
    PART.mkdir(exist_ok=True)
    while True:
        done = {x.stem for x in PART.glob("*.done")}
        if len(done) == 360:
            break
        names = sorted({x.stem for x in (CACHE / "trace").glob("*.npz")} - done)
        if names:
            for name in names:
                calculate(name)
        elif args.follow:
            time.sleep(2)
        else:
            raise RuntimeError("Need all 360 traces")
    with gzip.open(OUT / "components.csv.gz", "wt", newline="") as out:
        csv.writer(out).writerow(HEAD["policies"].split())
        for name in sorted(done):
            out.write((PART / f"{name}.csv").read_text())
    print("Secondary component checks finished")
