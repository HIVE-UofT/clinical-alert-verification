"""Probability gaps left by replay, before imposing any alert cutoff."""

from evidence import BASE, WIRES, NEW, Path, argparse, np
import pandas as pd
from zipfile import ZipFile
from scores import read_scores


def run(cache, out, archive):
    rows = []
    with ZipFile(archive) as z:
        for key in sorted(p.stem for p in (cache / "work").glob("*.npz")):
            scores = read_scores(z, key)
            p = scores["native"]
            with np.load(cache / "work" / (key + ".npz")) as rep:
                np.testing.assert_array_equal(p, rep["native"])
                for k in WIRES + NEW:
                    a, b = rep["joint_" + k], scores[k]
                    rows.append(
                        [
                            key,
                            k,
                            len(p),
                            np.max(np.abs(a - b)),
                            np.count_nonzero(a != b),
                            np.max(np.abs(p - b)),
                            np.count_nonzero(p != b),
                        ]
                    )
    assert len(rows) == 4680
    pd.DataFrame(
        rows,
        columns="key wire N joint_max_error joint_unequal native_max_error native_unequal".split(),
    ).to_csv(out / "residuals.csv", index=False)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", default=BASE / "cache", type=Path)
    args = ap.parse_args()
    run(args.cache, BASE / "results", BASE / "scores.zip")
