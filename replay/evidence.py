"""Archive sufficient statistics for new selection analyses, with no feature or outcome data.
For each split, wire and cutoff store masks of alert changes relative to native.
The reference probability vector supplies all distances and the output rounding signal.
"""

from pathlib import Path
import io, argparse
from zipfile import ZipFile, ZIP_DEFLATED
import numpy as np

BASE = Path(__file__).resolve().parent
WIRES = "d4 d6 d8 d10 d12 d15 binary32 half".split()
NEW = "jp10 jpdirect tl64 tl32 tl16".split()
T = (0.20, 0.35, 0.50)
FIELDS = "near sim split joint roundjoint sum32 q".split()


def masks(t, p, near, sim, split, joint, accum, q):
    ref = p > t
    m = [near] + [
        (a > t) != ref
        for a in (sim, split, joint, joint.astype("f").astype(float), accum, q)
    ]
    return np.packbits(np.array(m, dtype=bool), axis=-1)


def make(key, folder, root):
    cart = key.endswith(("Tree", "Leaf20"))
    with np.load(folder / ("cart" if cart else "work") / (key + ".npz")) as z:
        d = dict(z)
    if not cart:
        with np.load(root / "cache/trace" / (key + ".npz")) as z:
            np.testing.assert_array_equal(z["native"], d["native"])
            for k in z.files:
                if k.startswith(("near_", "sim_", "sum32_")):
                    d[k] = z[k]
        with np.load(root / "cache/fitted" / (key + ".npz")) as z:
            np.testing.assert_array_equal(z["native"], d["native"])
            for k in WIRES:
                d["q_" + k] = z[k]
        for sub, pairs in [
            ("treelite", zip(NEW[2:], ("binary64", "binary32", "half"))),
            ("jpmml", zip(NEW[:2], ("d10", "direct"))),
        ]:
            with np.load(folder / sub / (key + ".npz")) as z:
                for k, q in pairs:
                    d["q_" + k] = z[q]
    p = d["native"]
    assert np.isfinite(p).all()
    out = []
    for k in WIRES + ([] if cart else NEW):
        a = (
            k
            if cart
            else (k[:2] if k in NEW else ("pm" if k.startswith("d") else "ox"))
        )
        q = d["q_" + k]
        assert (
            q.shape == p.shape
            and np.isfinite(q).all()
            and q.min() >= -1e-6
            and q.max() <= 1.000001
        )
        out.append(
            [
                masks(
                    t,
                    p,
                    d["near_" + k],
                    d["sim_" + k],
                    d["split_" + a],
                    d["joint_" + k],
                    d["sum32_" + k],
                    q,
                )
                for t in T
            ]
        )
    buf = io.BytesIO()
    np.savez(buf, p=p, masks=np.array(out))
    return buf.getvalue()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=BASE.parent / "ensembles", type=Path)
    ap.add_argument("--cache", default=BASE / "cache", type=Path)
    ap.add_argument("--out", default=BASE / "decisions.zip", type=Path)
    ap.add_argument("--part", choices=["cart", "work", "all"], default="all")
    args = ap.parse_args()
    with ZipFile(args.out, "w", ZIP_DEFLATED, compresslevel=3) as z:
        for part, n in [("cart", 240), ("work", 360)]:
            if args.part not in (part, "all"):
                continue
            files = sorted((args.cache / part).glob("*.npz"))
            assert len(files) == n, (part, len(files))
            for i, f in enumerate(files):
                z.writestr(f.name, make(f.stem, args.cache, args.root))
                if i % 30 == 29:
                    print(part, i + 1, flush=True)
