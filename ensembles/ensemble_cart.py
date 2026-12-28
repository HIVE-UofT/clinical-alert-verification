"""Prepare transmitted values and trace individual trees."""
import json
import numpy as np
import pandas as pd

WIRES = ("d4", "d6", "d8", "d10", "d12", "d15", "binary32", "half")
CUTS = (0.2, 0.35, 0.5)


def transport(X, wire):
    if wire == "binary32":
        return X.astype("f").astype(float)
    if wire == "half":
        return X.astype("e").astype(float)
    return np.array(
        json.loads(
            pd.DataFrame(X).to_json(orient="values", double_precision=int(wire[1:]))
        )
    )


def trace(X, a, Y, wire):
    """Source traversal followed by a separate traversal on transmitted values."""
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
        near[active] |= abs(v - s) <= abs(w - v) + u
        raw[active] = np.minimum(raw[active], abs(x - s))
        scaled[active] = np.minimum(scaled[active], abs(x - s) / u)
        node[active] = np.where(v <= s, L[j], R[j])
    np.testing.assert_array_equal(a["positive"][node], a["native"])
    node.fill(0)
    active = np.arange(n)
    while len(active):
        active = active[L[node[active]] >= 0]
        j = node[active]
        node[active] = np.where(Y[active, F[j]] <= S[j], L[j], R[j])
    sim = a["positive"][node]
    # A single tree has only one contribution, so no accumulation is necessary.
    return {
        "native": a["native"],
        "raw": raw,
        "scaled": scaled,
        "near_" + wire: near,
        "sim_" + wire: sim,
        "sum32_" + wire: sim.astype("f").astype(float),
    }
