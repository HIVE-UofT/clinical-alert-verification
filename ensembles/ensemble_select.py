"""Source-only selection for tree ensembles. Never takes exported parameters or scores."""

import numpy as np

EMPTY = np.empty(0, int)


def order(x):
    return np.lexsort((np.random.default_rng(2027).permutation(len(x)), x))


def first(*signals):
    idx = []
    for mask in signals:
        candidates = np.flatnonzero(mask)
        for pos in candidates:
            if pos not in idx:
                idx.append(pos)
                break
    return np.asarray(idx, dtype=int)


def exclude(m, idx):
    a = m.copy()
    a[idx] = False
    return a


def plans(trace, t, wire="binary32", inclusive=False):
    p = trace["native"]
    if not 0 <= t <= 1 or not np.isfinite(p).all():
        raise ValueError("Invalid scores or threshold")
    op = np.greater_equal if inclusive else np.greater
    before = op(p, t)
    rank = order(abs(p - t))
    g = trace["scaled"] <= 1
    group = np.flatnonzero(g)
    is_onnx = wire in ("binary32", "half")
    shift = before != op(trace["sim_" + wire], t)
    out = before != op(p.astype("f").astype(float), t)
    tie = first(out & (p == t))
    rounding = out & is_onnx
    accumulation = (before != op(trace["sum32_" + wire], t)) & is_onnx
    near = trace["near_" + wire]
    base = first(shift, rounding)
    agg = first(shift, rounding, accumulation)
    available = exclude(near, agg)
    availall = exclude(np.ones(len(p), bool), base)
    b = first(rounding)
    return {
        "random": (EMPTY, EMPTY),
        "gini": (order(abs(p - 0.5)), EMPTY),
        "distance": (rank, EMPTY),
        "scaled": (order(trace["scaled"]), EMPTY),
        "nearest": (order(trace["raw"]), EMPTY),
        "split": (EMPTY, group),
        "combined": (rank[~g[rank]], group),
        "round_tie": (tie, np.flatnonzero(exclude(g, tie))),
        "bound": (b, np.flatnonzero(exclude(near, b))),
        "replay": (first(shift), EMPTY),
        "aware": (base, np.flatnonzero(exclude(near, base))),
        "aggregate": (np.r_[agg, rank[available[rank]]], EMPTY),
        "hybrid": (np.r_[base, rank[availall[rank]]], EMPTY),
    }


def allocation(rule, B, f, pool):
    k = 4 * B // 5
    c = min(len(f), k - k // 2 if rule == "combined" else k)
    a = min(len(pool), k // 2 if rule == "combined" else k - c)
    return c, a


def choose(trace, t, B, rule, wire="binary32", inclusive=False, seed=2027):
    n = len(trace["native"])
    if not (isinstance(B, (int, np.integer)) and 5 <= B <= n):
        raise ValueError("Invalid budget")
    f, pool = plans(trace, t, wire, inclusive)[rule]
    c, a = allocation(rule, B, f, pool)
    rng = np.random.default_rng(seed)
    idx = np.r_[f[:c], rng.choice(pool, a, replace=False)]
    remaining = np.setdiff1d(np.arange(n), idx)
    return rng.permutation(
        np.r_[idx, rng.choice(remaining, B - len(idx), replace=False)]
    )
