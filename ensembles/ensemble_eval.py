"""Compare matched alerts and compute exact sampling probabilities. No fitting here."""

from pathlib import Path
import argparse, csv, gzip, json, math, time
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from ensemble_select import plans, allocation

ROOT = Path(__file__).resolve().parent
CACHE = ROOT / "cache"
PART = CACHE / "eval"
OUT = ROOT / "results"
SETTINGS = ("d4", "d6", "d8", "d10", "d12", "d15", "binary32", "half")
BUDGETS = (5, 10, 20, 30, 40, 50, 60, 70, 80, 90, 100)
HEAD = {
    "alerts": "data seed model wire t inclusive N D added ties nearN outsideNear replayD replayTP roundTP sum32TP outsideBoth",
    "scores": "data seed model wire N trees minQ maxQ maxError meanError above1e6 negQ gt1 replayLeafMoves replayRows replayScoreGT1e6 nearN",
    "policies": "data seed model wire t inclusive rule B N D S F a c h P",
}


def sample_probs(key, tag, scheme, z, D):
    n = len(z)
    f, g = scheme
    s = len(g)
    F = int(z[g].sum())
    obs = np.cumsum(z[f[:80]])
    for b in BUDGETS:
        c, a = allocation(tag, b, f, g)
        h = int(obs[c - 1]) if c else 0
        r = b - c - a
        missed = (
            0
            if h or s - F < a or n - a - c - D < r
            else math.comb(s - F, a) * math.comb(n - a - c - D, r)
        )
        total = math.comb(s, a) * math.comb(n - a - c, r)
        yield (*key, tag, b, n, D, s, F, a, c, h, (total - missed) / total)


def analyse(name):
    data, seed, kind = name.split("_")
    f = CACHE / "fitted" / name
    meta = json.loads(f.with_suffix(".json").read_text())
    with np.load(f.with_suffix(".npz")) as arr:
        scores = dict(arr)
    with np.load(CACHE / "trace" / f"{name}.npz") as arr:
        tr = dict(arr)
    p = scores["native"]
    np.testing.assert_array_equal(tr["native"], p)
    rows = {k: [] for k in HEAD}
    pt = p.astype("f").astype(float)
    n = len(p)
    for w in SETTINGS:
        prefix = data, seed, kind, w
        near = tr["near_" + w]
        a = int(near.sum())
        q = scores[w]
        err = abs(p - q)
        sim = tr["sim_" + w]
        moves = tr["changes_" + w]
        rows["scores"].append(
            (
                *prefix,
                n,
                meta["trees"],
                q.min(),
                q.max(),
                err.max(),
                err.mean(),
                (err > 1e-6).sum(),
                (q < 0).sum(),
                (q > 1).sum(),
                moves.sum(),
                (moves > 0).sum(),
                (abs(q - sim) > 1e-6).sum(),
                a,
            )
        )
        for j in range(1, 20):
            t = j / 20
            for inc, op in enumerate((np.greater, np.greater_equal)):
                key = (*prefix, t, inc)
                before = op(p, t)
                after = op(q, t)
                z = before != after
                D = int(z.sum())
                replay = before != op(sim, t)
                rounding = (before != op(pt, t)) & (w in ("binary32", "half"))
                acc = (before != op(tr["sum32_" + w], t)) & (w in ("binary32", "half"))
                rows["alerts"].append(
                    (
                        *key,
                        n,
                        D,
                        (z & after).sum(),
                        (z & (p == t)).sum(),
                        a,
                        (z & ~near).sum(),
                        replay.sum(),
                        (z & replay).sum(),
                        (z & rounding).sum(),
                        (z & acc).sum(),
                        (z & ~(near | rounding)).sum(),
                    )
                )
                if D and j in (4, 7, 10):
                    for tag, scheme in plans(tr, t, w, bool(inc)).items():
                        rows["policies"].extend(sample_probs(key, tag, scheme, z, D))
    for k in HEAD:
        with (PART / f"{name}.{k}").open("w", newline="") as stream:
            csv.writer(stream).writerows(rows[k])
    (PART / f"{name}.done").touch()
    return name


def gather(names):
    for k in HEAD:
        if k == "policies":
            stream = gzip.open(OUT / (k + ".csv.gz"), "wt", newline="", compresslevel=5)
        else:
            stream = (OUT / (k + ".csv")).open("w", newline="")
        with stream:
            csv.writer(stream).writerow(HEAD[k].split())
            for name in names:
                stream.write((PART / f"{name}.{k}").read_text())
    print("Complete fits in results:", len(names), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--follow", action="store_true")
    p.add_argument("--snapshot", action="store_true")
    p.add_argument("--workers", type=int, default=1)
    args = p.parse_args()
    PART.mkdir(exist_ok=True)
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        while True:
            done = {f.stem for f in PART.glob("*.done")}
            if args.snapshot or len(done) == 360:
                break
            available = {f.stem for f in (CACHE / "trace").glob("*.npz")} - done
            if available:
                for name in pool.map(analyse, sorted(available)):
                    print(name, flush=True)
            elif args.follow:
                time.sleep(2)
            else:
                raise RuntimeError("Need all 360 model traces.")
    gather(sorted(done))
