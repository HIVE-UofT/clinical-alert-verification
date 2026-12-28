"""Reconstruct source paths and predict how each numeric input format may alter them.

No exported tree, score or label enters trace_all. Inputs are finite numeric features
in the original order. The supplementary rounded sums approximate a possible float32
aggregation order and do not claim to reproduce any particular reader.
"""

import ctypes as c
from functools import lru_cache
from pathlib import Path
import os
import subprocess
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
from scipy.special import expit
from sklearn.ensemble import (
    RandomForestClassifier,
    GradientBoostingClassifier,
    HistGradientBoostingClassifier,
)


@lru_cache(maxsize=1)
def _routine():
    with TemporaryDirectory() as temp:
        lib = str(Path(temp) / "walk.so")
        subprocess.run(
            [
                os.environ.get("CXX", "g++"),
                "-std=c++17",
                "-O3",
                "-ffp-contract=off",
                "-fPIC",
                "-shared",
                str(Path(__file__).with_name("walk.cpp")),
                "-o",
                lib,
            ],
            check=True,
        )
        fun = c.CDLL(lib).trace_tree
    fun.argtypes = [c.c_int] * 3 + [c.c_void_p] * 10 + [c.c_double] + [c.c_void_p] * 6
    fun.restype = None
    return fun


def _trees(model):
    if isinstance(model, HistGradientBoostingClassifier):
        for (step,) in model._predictors:
            a = step.nodes
            if a["is_categorical"].any():
                raise ValueError("Categorical splits are outside this experiment")
            yield (
                np.where(a["is_leaf"], -1, a["left"].astype("int64")),
                a["right"],
                a["feature_idx"],
                a["num_threshold"],
                a["value"],
            )
    else:
        forest = isinstance(model, RandomForestClassifier)
        steps = model.estimators_ if forest else model.estimators_[:, 0]
        for est in steps:
            a = est.tree_
            value = (
                a.value[:, 0, 1] if forest else model.learning_rate * a.value[:, 0, 0]
            )
            yield a.children_left, a.children_right, a.feature, a.threshold, value


def trace_all(model, X, wires):
    """Return native risks and single-tree path/score diagnostics for each transmission format."""
    x = np.ascontiguousarray(X, dtype=np.float64)
    forest = isinstance(model, RandomForestClassifier)
    hist = isinstance(model, HistGradientBoostingClassifier)
    if not (hist or forest or isinstance(model, GradientBoostingClassifier)):
        raise TypeError(type(model))
    if not np.array_equal(model.classes_, [0, 1]) or (
        forest and model.n_jobs not in [1, None]
    ):
        raise ValueError(
            "Binary 0/1 classification and deterministic forest order required"
        )
    if not forest and model.loss != "log_loss":
        raise ValueError("Only logistic boosting is supported")
    n, d = x.shape
    k = len(wires)
    if not (
        0 < k <= 64
        and d == model.n_features_in_
        and n > 0
        and n * (k + 1) < 2**31
        and n * d < 2**31
    ):
        raise ValueError("Invalid dimensions")
    v = x if hist else x.astype(np.float32).astype(float)
    w = np.ascontiguousarray(np.stack(list(wires.values()), axis=-1), dtype=np.float64)
    if w.shape != (n, d, k) or not np.isfinite(w).all() or not np.isfinite(v).all():
        raise ValueError("Supply finite prepared inputs in matching numerical arrays")
    max_shift = np.max(abs(w - v[:, :, None]), axis=2)
    df = (
        pd.DataFrame(x, columns=model.feature_names_in_)
        if hasattr(model, "feature_names_in_")
        else x
    )
    native = model.predict_proba(df)[:, 1]
    if forest:
        divisor = len(model.estimators_)
        bias = 0.0
    elif hist:
        divisor = 1.0
        bias = float(model._baseline_prediction[0, 0])
    else:
        divisor = 1.0
        if model.init not in (None, "zero"):
            raise ValueError("Only constant initial predictions are supported")
        bias = float(model._raw_predict_init(x[:1])[0, 0])
    scaled = np.full(n, np.inf)
    raw = scaled.copy()
    near = np.zeros((n, k), dtype=np.bool_)
    sums = np.full((n, k + 1), bias, dtype=np.float64)
    rounded = np.zeros((n, k), dtype=np.float32)
    changes = np.zeros((n, k), dtype=np.int32)
    step = _routine()
    for l, r, f, t, value in _trees(model):
        inside = l != -1
        if (
            np.any((f[inside] >= d) | (f[inside] < 0))
            or not np.isfinite(t[inside]).all()
        ):
            raise ValueError("Invalid numerical tree")
        u = np.spacing(np.abs(t).astype(np.float32)).astype(float)
        inputs = (
            [x, v, w, max_shift]
            + [np.ascontiguousarray(a, dtype=np.int64) for a in (l, r, f)]
            + [np.ascontiguousarray(a, dtype=np.float64) for a in (t, u, value)]
        )
        step(
            n,
            d,
            k,
            *(a.ctypes.data for a in inputs),
            divisor,
            *(a.ctypes.data for a in (scaled, raw, near, sums, rounded, changes)),
        )
    if forest:
        prob = sums / divisor
    else:
        prob = np.column_stack(
            [
                model._loss.predict_proba(sums[:, j].copy().reshape(n, 1))[:, 1]
                for j in range(k + 1)
            ]
        )
        rounded = expit(rounded + np.float32(bias))
    np.testing.assert_allclose(prob[:, 0], native, rtol=0, atol=2e-14)
    if np.any((changes > 0) & ~near):
        raise ValueError("A replayed change was not flagged")
    ans = {"native": native, "scaled": scaled, "raw": raw}
    for j, wire in enumerate(wires):
        same = changes[:, j] == 0
        np.testing.assert_array_equal(prob[same, j + 1], prob[same, 0])
        sim = np.where(same, native, prob[:, j + 1])
        ans.update(
            {
                "near_" + wire: near[:, j],
                "sim_" + wire: sim,
                "changes_" + wire: changes[:, j],
                "sum32_" + wire: rounded[:, j].astype(float),
            }
        )
    return ans


def _check():
    """Exercise exact and adjacent split ties against an independent scalar walk."""
    rng = np.random.default_rng(1122)
    x = rng.normal(size=(512, 4))
    y = rng.integers(0, 2, size=512)
    for model in (
        RandomForestClassifier(n_estimators=13, max_depth=4, n_jobs=1, random_state=1),
        GradientBoostingClassifier(n_estimators=13, random_state=1),
        HistGradientBoostingClassifier(max_iter=13, random_state=0),
    ):
        model.fit(x, y)
        hist = isinstance(model, HistGradientBoostingClassifier)
        forest = isinstance(model, RandomForestClassifier)
        trees = list(_trees(model))
        sample = x[:80].copy()
        j, s = trees[0][2][0], trees[0][3][0]
        sample[:20, j] = s
        sample[20:40, j] = np.nextafter(s, -np.inf)
        sample[40:60, j] = np.nextafter(s, np.inf)
        v = sample if hist else sample.astype(np.float32).astype(float)
        wires = {
            "source": v,
            "double": sample,
            "half": sample.astype(np.float16).astype(float),
            "rounded": sample.round(4),
        }
        out = trace_all(model, sample, wires)
        # Native comparisons for which the standard estimator can consume
        # the transmitted values exactly, without rounding those values again.
        for name, sent in wires.items():
            if hist or np.array_equal(sent, sent.astype(np.float32).astype(float)):
                np.testing.assert_array_equal(
                    model.predict_proba(sent)[:, 1], out["sim_" + name]
                )
            for row, obs in enumerate(sample):
                raw = scaled = np.inf
                near = False
                changed = 0
                acc = np.float32(0.0)
                for left, right, feature, threshold, values in trees:
                    a = b = 0
                    while left[a] != -1:
                        f, split = feature[a], threshold[a]
                        size = np.float32(abs(split))
                        ulp = float(np.nextafter(size, np.float32(np.inf))) - float(
                            size
                        )
                        gap = abs(obs[f] - split)
                        raw = min(raw, gap)
                        scaled = min(scaled, gap / ulp)
                        val = v[row, f]
                        near |= abs(val - split) <= abs(sent[row, f] - val) + ulp
                        a = left[a] if val <= split else right[a]
                    while left[b] != -1:
                        b = (
                            left[b]
                            if sent[row, feature[b]] <= threshold[b]
                            else right[b]
                        )
                    changed += int(a != b)
                    acc += np.float32(values[b] / (len(trees) if forest else 1))
                if not forest:
                    offset = (
                        model._baseline_prediction[0, 0]
                        if hist
                        else model._raw_predict_init(sample[:1])[0, 0]
                    )
                    acc = expit(acc + np.float32(offset))
                assert out["sum32_" + name][row] == acc
                assert (out["raw"][row], out["scaled"][row]) == (raw, scaled)
                assert out["near_" + name][row] == near
                assert out["changes_" + name][row] == changed
        print(type(model).__name__, "passed")


if __name__ == "__main__":
    _check()
