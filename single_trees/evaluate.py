"""single-tree policy comparison and plot data. Source selection never sees exported scores."""

import numpy as np, csv, math, io, zipfile, argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from policy import trace, transport, targeted, masks

base = Path(__file__).resolve().parent
out = base / "results"
W = ["d4", "d6", "d8", "d10", "d12", "d15", "binary32", "half"]
BUD = [5, 10, 20, 30, 40, 50, 60, 70, 80, 90, 100]
empty = np.array([], int)


def get(z, k):
    with np.load(io.BytesIO(z.read(k))) as x:
        return dict(x)


def order(v):
    return np.lexsort((np.random.default_rng(2027).permutation(len(v)), v))


def setups(p, a, raw, scaled, t, inc):
    rank = order(abs(p - t))
    g = np.flatnonzero(scaled <= 1)
    other = rank[scaled[rank] > 1]
    absolute = np.flatnonzero(raw <= 1e-7)
    absother = rank[raw[rank] > 1e-7]
    op = np.greater_equal if inc else np.greater
    tie = np.flatnonzero((p == t) & (op(p.astype("f").astype(float), t) != op(p, t)))[
        :1
    ]
    return {
        "random": (empty, empty),
        "split": (empty, g),
        "distance": (rank, empty),
        "combined": (other, g),
        "split30": (other, g),
        "split10": (other, g),
        "round_tie": (tie, np.setdiff1d(g, tie)),
        "absolute": (empty, absolute),
        "abscombined": (absother, absolute),
        "nearest": (order(raw), empty),
        "scaled": (order(scaled), empty),
        "leaf": (a["distinct"], empty),
        "edge": (a["edge"], empty),
        "gini": (order(abs(p - 0.5)), empty),
        "alert": (empty, np.flatnonzero(op(p, t))),
        "band": (empty, np.flatnonzero(abs(p - t) < 0.05)),
    }


def evalplan(r, f, g, z, D, n, header, rows):
    s = len(g)
    F = int(z[g].sum())
    obs = np.cumsum(z[f[:80]])
    budgets = (
        BUD
        if r
        in [
            "random",
            "split",
            "distance",
            "combined",
            "round_tie",
            "aware",
            "bound",
            "replay",
            "expanded",
            "absolute",
            "gini",
            "split30",
            "split10",
            "abscombined",
            "nearest",
            "scaled",
            "alert",
            "band",
        ]
        else [50]
    )
    for b in budgets:
        size = b * 4 // 5
        k = {
            "combined": size // 2,
            "abscombined": size // 2,
            "split30": 3 * size // 4,
            "split10": size // 4,
        }.get(r, None)
        c = min(len(f), size if k is None else size - k)
        h = int(obs[c - 1]) if c else 0
        take = min(s, size - c if k is None else k)
        fill = b - c - take
        top = (
            0
            if h or s - F < take or n - take - c - D < fill
            else math.comb(s - F, take) * math.comb(n - take - c - D, fill)
        )
        bottom = math.comb(s, take) * math.comb(n - take - c, fill)
        rows.append((*header, r, b, n, D, s, F, take, c, h, (bottom - top) / bottom))


def worker(name):
    scores = []
    policy = []
    dots = []
    flags = []
    data, seed, mode, kind = Path(name).stem.split("_")
    key = (data, seed, kind)
    with (
        zipfile.ZipFile(base.parent / "numbers.zip") as num,
        zipfile.ZipFile(base / "predictions.zip") as pred,
    ):
        a = get(num, name)
        X = get(num, name.rsplit("_", 1)[0] + ".npz")["X"]
        exported = get(pred, name)
    p = a["native"]
    n = len(p)
    src = {
        k: a[k]
        for k in [
            "left",
            "right",
            "feature",
            "threshold",
            "positive",
            "native",
            "distinct",
            "edge",
        ]
    }
    presets = {}
    for wire in W:
        Y = transport(X, wire)
        near, raw, scaled, sim = trace(X, src, Y)
        if not presets:
            assert np.array_equal(scaled <= 1, a["split"])
            presets = {
                (t, i): setups(p, src, raw, scaled, t, i)
                for t in (0.2, 0.35, 0.5)
                for i in (0, 1)
            }
        extended = trace(X, src, Y, 1.5)[0] if wire.startswith("d") else near
        q = exported["onnx" if wire == "binary32" else wire]
        qsim = sim.astype("f").astype(float) if wire in ("binary32", "half") else sim
        e = abs(q - p)
        flags.append(
            (
                *key,
                wire,
                n,
                int((scaled <= 1).sum()),
                int(near.sum()),
                int(extended.sum()),
                int((e > 1e-6).sum()),
                e.max(),
                int((qsim != q).sum()),
                int((abs(qsim - q) > 1e-6).sum()),
                int((q != p.astype("f").astype(float)).sum()),
            )
        )
        if (
            kind == "Leaf20"
            and data in ("Diabetes", "Support")
            and wire in ("d4", "d10", "half")
        ):
            tab = np.unique(np.c_[p, q], axis=0, return_counts=True)
            dots.extend([(*key, wire, x, y, int(c)) for (x, y), c in zip(*tab)])
        for inc in (0, 1):
            op = np.greater_equal if inc else np.greater
            for j in range(5, 100, 5):
                t = j / 100
                r = op(p, t)
                c = op(q, t)
                z = r != c
                D = int(z.sum())
                shift, oq = masks(p, sim, t, wire, inc)
                head = (*key, wire, t, inc)
                scores.append(
                    (
                        *head,
                        n,
                        D,
                        int((z & c).sum()),
                        int((z & (p == t)).sum()),
                        int((z & (scaled > 1)).sum()),
                        int((z & ~near).sum()),
                        int((z & ~extended).sum()),
                        int((z & ~(near | oq)).sum()),
                        int((op(qsim, t) != c).sum()),
                    )
                )
                if t not in (0.2, 0.35, 0.5) or not D:
                    continue
                options = presets[t, inc].copy()
                for rule in ["aware", "bound", "replay", "expanded"]:
                    options[rule] = targeted(
                        extended if rule == "expanded" else near, shift, oq, rule
                    )
                for rule, (fixed, g) in options.items():
                    evalplan(rule, fixed, g, z, D, n, head, policy)
    return scores, policy, dots, flags


def main(workers):
    with zipfile.ZipFile(base / "predictions.zip") as z:
        names = sorted(z.namelist())
    assert len(names) == 240
    files = []
    import gzip

    head = "data seed model wire t inclusive "
    for fname, cols in [
        (
            "alerts.csv",
            head
            + "N D added ties outsideOld outsideNew outsideExpanded outsideBoth simulationErrors",
        ),
        ("policies.csv.gz", head + "rule B N D S F a c h P"),
        ("pairs.csv.gz", "data seed model wire p q count"),
        (
            "flags.csv",
            "data seed model wire N old near expanded above1e6 maximum replayUnequal replayAbove1e6 unequalF32",
        ),
    ]:
        f = (
            gzip.open(out / fname, "wt", compresslevel=3)
            if fname.endswith("gz")
            else (out / fname).open("w")
        )
        w = csv.writer(f)
        w.writerow(cols.split())
        files.append((f, w))
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for i, tables in enumerate(pool.map(worker, names)):
            for (_, w), v in zip(files, tables):
                w.writerows(v)
            if i % 20 == 19:
                print(i + 1, flush=True)
    for f, w in files:
        f.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=4)
    main(parser.parse_args().workers)
