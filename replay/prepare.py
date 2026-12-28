"""Four-way numerical replay. Only use locally generated jobs from ensemble_fit.py."""

from numerical_replay import aligned, multiple
from trace_inputs import transmitted
from ensemble_trace import trace_all, _trees
import argparse, joblib
from pathlib import Path
import numpy as np
from concurrent.futures import ProcessPoolExecutor


def single(key):
    data, seed, kind = key.split("_")
    x = np.load(args.root / f"cache/{data}_{seed}.npz")["X"]
    src = args.root / "cache/fitted" / key
    m = joblib.load(src.with_suffix(".joblib")).steps[-1][1]
    pm, ox = [aligned(m, kind, src.with_suffix(ext)) for ext in (".pmml", ".onnx")]
    native_cuts = np.concatenate([s[l >= 0] for l, r, f, s, val in _trees(m)])
    tl = np.load(args.treelite / (key + ".npz"))["splits"]
    v = x if kind == "HB" else x.astype("f").astype(float)
    cast = lambda a: a if kind == "HB" else a.astype("f").astype(float)
    jp = cast(pm)
    w = transmitted(x)
    extra = {
        "jp10": cast(w["d10"]),
        "jpdirect": v,
        "tl64": x,
        "tl32": w["binary32"],
        "tl16": w["half"],
    }
    tr = trace_all(m, x, extra)
    p = tr["native"]
    old = np.load(args.root / "cache/trace" / (key + ".npz"))
    np.testing.assert_array_equal(old["native"], p)
    cuts = {"ox": ox, "pm": pm, "jp": jp, "tl": tl}
    cases = {"split_" + k: (v, s) for k, s in cuts.items()}
    cases.update({"verify_" + k: (w[k], native_cuts) for k in ("d10", "binary32")})
    for k, a in {**w, **extra}.items():
        engine = k[:2] if k in extra else ("ox" if k in ("binary32", "half") else "pm")
        cases["joint_" + k] = (a, cuts[engine])
    scores = multiple(m, x, cases, p)
    for k in ("d10", "binary32"):
        np.testing.assert_allclose(
            scores.pop("verify_" + k), old["sim_" + k], atol=2e-14, rtol=0
        )
    np.savez(
        args.out / (key + ".npz"),
        **scores,
        **{k: v for k, v in tr.items() if not k.startswith("changes_")},
    )
    return key


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    for k in ("root", "out", "treelite"):
        ap.add_argument("--" + k, required=True, type=Path)
    ap.add_argument("--workers", default=1, type=int)
    args = ap.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    keys = sorted(
        f.stem for f in args.treelite.glob("*.npz") if not (args.out / f.name).exists()
    )
    with ProcessPoolExecutor(args.workers) as pool:
        for key in pool.map(single, keys):
            print(key, flush=True)
