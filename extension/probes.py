"""Check the installed Hummingbird CPU path on small fitted examples.

Run with the Hummingbird target environment. These probes do not use the study data
or change the replay rules. They characterize a particular implementation.
They neither prove equivalence nor cover categorical or missing inputs.
"""

from importlib.metadata import version
import json
from pathlib import Path

import numpy as np
from hummingbird.ml import constants, convert
from sklearn.ensemble import (
    GradientBoostingClassifier,
    HistGradientBoostingClassifier,
    RandomForestClassifier,
)
import torch


def export(model):
    settings = {
        constants.TREE_IMPLEMENTATION: "tree_trav",
        constants.TREE_OP_PRECISION_DTYPE: "float32",
        constants.N_THREADS: 1,
    }
    engine = convert(model, "torch", device="cpu", extra_config=settings)
    (tree,) = engine.model._operators
    if tree.thresholds.dtype != torch.float32 or tree.values.dtype != torch.float32:
        raise ValueError("Unexpected threshold or leaf precision")
    return engine, tree


def scores(model, engine, x):
    x = np.asarray(x, dtype=np.float64).reshape(-1, 1)
    p = model.predict_proba(x)[:, 1]
    q = engine.predict_proba(x.astype(np.float32))
    if (
        q.dtype != np.float32
        or q.shape != (len(x), 2)
        or list(model.classes_) != [0, 1]
        or not np.isfinite(q).all()
    ):
        raise ValueError("Expected finite binary class probabilities in binary32")
    return {
        "input": x.ravel().tolist(),
        "wire": x.ravel().astype("f").tolist(),
        "source": p.tolist(),
        "target": q[:, 1].tolist(),
    }


def stump(family, a, b):
    options = dict(max_depth=1, random_state=0)
    if family == "RF":
        fit = RandomForestClassifier(n_estimators=1, bootstrap=False, **options)
    elif family == "GB":
        fit = GradientBoostingClassifier(n_estimators=1, **options)
    else:
        fit = HistGradientBoostingClassifier(max_iter=1, **options)
    fit.fit(np.repeat([a, b], 32).reshape(-1, 1), np.repeat([0, 1], 32))
    if family == "HB":
        split = fit._predictors[0][0].nodes["num_threshold"][0]
    else:
        fitted = fit.estimators_[0] if family == "RF" else fit.estimators_[0, 0]
        split = fitted.tree_.threshold[0]
    engine, tree = export(fit)
    cutoff = np.float32(tree.thresholds[0].item())
    # The last double lies above the stored threshold but narrows to equality.
    test = [
        np.nextafter(cutoff, np.float32(-np.inf)),
        cutoff,
        np.nextafter(cutoff, np.float32(np.inf)),
        np.nextafter(float(cutoff), np.inf),
    ]
    result = scores(fit, engine, test)
    np.testing.assert_array_equal(
        np.array(result["target"]) > 0.5, [False, False, True, False]
    )
    np.testing.assert_equal(split, (a + b) / 2)
    expected = -1.0 if family == "HB" and split == 0.0 else np.float32(split)
    np.testing.assert_equal(cutoff, expected)
    result.update(source_split=float(split), stored_split=float(cutoff))
    if split == 0:
        result["at_source_split"] = scores(fit, engine, [0.0])
        np.testing.assert_equal(
            result["at_source_split"]["target"][0] > 0.5, family == "HB"
        )
    return result


def zero_leaf():
    # The middle group has the population event rate, so its update is zero.
    x = np.repeat([1.0, 2.0, 3.0], 20).reshape(-1, 1)
    y = np.r_[np.zeros(20, dtype=int), [0, 1] * 10, np.ones(20, dtype=int)]
    model = HistGradientBoostingClassifier(
        max_iter=1, max_depth=2, min_samples_leaf=2, random_state=0
    ).fit(x, y)
    nodes = model._predictors[0][0].nodes
    (idx,) = np.flatnonzero(nodes["is_leaf"].astype(bool) & (nodes["value"] == 0))
    engine, tree = export(model)
    result = scores(model, engine, [1.0, 2.0, 3.0])
    result.update(
        source_leaf=float(nodes["value"][idx]), stored_leaf=tree.values[idx, 0].item()
    )
    np.testing.assert_equal(result["source"][1], 0.5)
    np.testing.assert_equal(result["stored_leaf"], -1.0)
    np.testing.assert_allclose(result["target"][1], 1 / (1 + np.exp(1)), rtol=1e-6)
    return result


def forest_sum(count):
    # Identical stumps have leaf fractions 1/5 and 4/5, with no path ambiguity.
    x = np.repeat([1.0, 2.0], 5).reshape(-1, 1)
    y = [0, 0, 0, 0, 1, 0, 1, 1, 1, 1]
    model = RandomForestClassifier(
        n_estimators=count, max_depth=1, bootstrap=False, random_state=0
    ).fit(x, y)
    engine, tree = export(model)
    result = scores(model, engine, [1.0, 2.0])
    terms = tree.values.detach().reshape(count, 3, 2)[:, 1:, :]
    np.testing.assert_array_equal(
        terms[0, :, 1].numpy(), np.float32(np.array([0.20, 0.80]) / count)
    )
    expected = terms.permute(1, 0, 2).contiguous().sum(1)[:, 1].numpy()
    np.testing.assert_array_equal(result["target"], expected)
    result.update(
        n_trees=count,
        per_tree_contribution=terms[0, :, 1].tolist(),
        rounded_source=np.float32(result["source"]).tolist(),
        source_above_020=result["source"][0] > 0.20,
        target_above_020=result["target"][0] > 0.20,
    )
    return result


def main():
    torch.set_num_threads(1)
    prev = float(np.nextafter(np.float32(4), np.float32(0)))
    checks = {
        "versions": {
            p: version(p) for p in ("scikit-learn", "numpy", "hummingbird-ml", "torch")
        },
        "implementation": "tree_trav, CPU, binary32 features and tree operations",
        "test_order": [
            "previous binary32",
            "stored split",
            "next binary32",
            "next binary64 above stored split narrowed to binary32",
        ],
        "stumps": {
            f: {"round_up": stump(f, prev, 4.0), "zero": stump(f, -1.0, 1.0)}
            for f in ("RF", "GB", "HB")
        },
        "histogram_zero_leaf": zero_leaf(),
        "forest_aggregation": [forest_sum(k) for k in (1, 5, 100)],
        "scope": "Synthetic probes. No study estimates. Reduction order may depend "
        "on device, software version, tensor shape and batch size.",
    }
    path = Path(__file__).resolve().parent / "results" / "probes.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(checks, indent=2, allow_nan=False) + "\n")
    print(path)


if __name__ == "__main__":
    main()
