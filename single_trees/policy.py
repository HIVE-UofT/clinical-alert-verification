"""Select row positions using only source CART arrays and declared numeric formats."""

import numpy as np
import pandas as pd
import json


def transport(X, wire):
    if wire == "binary32":
        return X.astype("f").astype(float)
    if wire == "half":
        return X.astype("e").astype(float)
    if wire not in ["d4", "d6", "d8", "d10", "d12", "d15"]:
        raise ValueError(wire)
    return np.array(
        json.loads(
            pd.DataFrame(X).to_json(orient="values", double_precision=int(wire[1:]))
        )
    )


def trace(X, a, Y, multiplier=1.0):
    L, R, F, S = [a[k] for k in ("left", "right", "feature", "threshold")]
    n = len(X)
    node = np.zeros(n, int)
    near = np.zeros(n, bool)
    raw = np.full(n, np.inf)
    scaled = raw.copy()
    active = np.arange(n)
    while len(active):
        active = active[L[node[active]] >= 0]
        j = node[active]
        s = S[j]
        x = X[active, F[j]]
        v = x.astype("f").astype(float)
        w = Y[active, F[j]]
        u = np.spacing(abs(s).astype("f")).astype(float)
        near[active] |= abs(v - s) <= abs(w - v) + multiplier * u
        raw[active] = np.minimum(raw[active], abs(x - s))
        scaled[active] = np.minimum(scaled[active], abs(x - s) / u)
        node[active] = np.where(v <= s, L[j], R[j])
    assert np.array_equal(a["positive"][node], a["native"])
    node.fill(0)
    active = np.arange(n)
    while len(active):
        active = active[L[node[active]] >= 0]
        j = node[active]
        node[active] = np.where(Y[active, F[j]] <= S[j], L[j], R[j])
    return near, raw, scaled, a["positive"][node]


def masks(p, sim, t, wire, inclusive=False):
    op = np.greater_equal if inclusive else np.greater
    r = op(p, t)
    shift = op(sim, t) != r
    out = op(p.astype("f").astype(float), t) != r
    return shift, out if wire in ("half", "binary32") else np.zeros(len(p), bool)


def targeted(near, shift, out, kind):
    fixed = []
    for candidates in [
        shift if kind != "bound" else None,
        out if kind != "replay" else None,
    ]:
        if candidates is None:
            continue
        options = np.flatnonzero(candidates)
        if len(options) and int(options[0]) in fixed:
            options = options[1:]
        if len(options):
            fixed.append(int(options[0]))
    other = near.copy() if kind != "replay" else np.zeros_like(near)
    other[fixed] = False
    return np.asarray(fixed, int), np.flatnonzero(other)


def choose(X, a, t, B, kind, wire="binary32", inclusive=False, seed=2027):
    n = len(X)
    if not (isinstance(B, (int, np.integer)) and 5 <= B <= n and 0 <= t <= 1):
        raise ValueError("Invalid budget or cutoff")
    if X.ndim != 2 or not np.isfinite(X).all() or len(a["native"]) != n:
        raise ValueError("Expected finite aligned test matrix")
    p = a["native"]
    k = 4 * B // 5
    g = f = np.array([], int)
    if kind in ("split", "combined", "aware", "bound", "replay"):
        near, raw, scaled, sim = trace(X, a, transport(X, wire))
        if kind in ("aware", "bound", "replay"):
            f, g = targeted(near, *masks(p, sim, t, wire, inclusive), kind)
        else:
            g = np.flatnonzero(scaled <= 1)
    if kind in ("distance", "combined"):
        rank = np.lexsort((np.random.default_rng(2027).permutation(n), abs(p - t)))
        if kind == "combined":
            f = rank[scaled[rank] > 1][: k - 2 * B // 5]
        else:
            f = rank[:k]
    if kind not in (
        "random",
        "distance",
        "split",
        "combined",
        "aware",
        "bound",
        "replay",
    ):
        raise ValueError(kind)
    rng = np.random.default_rng(seed)
    quota = 2 * B // 5 if kind == "combined" else k - len(f)
    idx = np.r_[f, rng.choice(g, min(len(g), quota), replace=False)]
    rest = np.setdiff1d(np.arange(n), idx)
    return rng.permutation(np.r_[idx, rng.choice(rest, B - len(idx), replace=False)])
