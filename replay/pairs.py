"""Check the paired examples in Figures 1 and 2 and the overlap across readers."""

import io
from zipfile import ZipFile
import numpy as np
from evidence import BASE, FIELDS, T, WIRES, NEW
from scores import read_scores
from ranking import rank


def check():
    names = WIRES + NEW
    total = np.zeros(3, dtype=int)
    with ZipFile(BASE / "decisions.zip") as ds, ZipFile(BASE / "scores.zip") as zs:
        for name in ds.namelist():
            if name.endswith(("Tree.npz", "Leaf20.npz")):
                continue
            with np.load(io.BytesIO(ds.read(name))) as a:
                p, mask = a["p"], a["masks"]

            def get(wire, field):
                return mask[names.index(wire), :, FIELDS.index(field)]

            for w in NEW:
                np.testing.assert_array_equal(get(w, "q"), get(w, "sim"))
                np.testing.assert_array_equal(get(w, "q"), get(w, "joint"))
            for w, gt in [("binary32", "tl32"), ("half", "tl16")]:
                np.testing.assert_array_equal(get(w, "sim"), get(gt, "q"))
            total += np.unpackbits(get("tl32", "q"), axis=1).sum(axis=1, dtype=int)
            if name == "Diabetes_2028_RF.npz":
                scores = read_scores(zs, name[:-4])
                changes = (p > 0.5) != (scores["d10"] > 0.5)
                ii = np.flatnonzero(changes)
                biggest = ii[np.argmax(abs(p[ii] - scores["d10"][ii]))]

                def at_half(field):
                    return np.unpackbits(
                        get("d10", field)[T.index(0.5)], count=len(p)
                    ).astype(bool)

                z = dict(
                    native=p,
                    near_d10=at_half("near"),
                    joint_d10=(p > 0.5) ^ at_half("joint"),
                    sum32_d10=(p > 0.5) ^ at_half("sum32"),
                )
                assert rank(z, 0.5, "d10", "joint")[0] == biggest
                order = rank(z, 0.5, "d10", "closest")
                assert order[43] == biggest and changes[order[1]]
    assert tuple(total) == (1708, 1384, 1113)
    print("Paired reader masks and the diabetes forest example match.")


if __name__ == "__main__":
    check()
