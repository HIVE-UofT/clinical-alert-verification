"""Replay using the original tree structure and leaf values. No target scores."""

import sys, os, subprocess, tempfile, ctypes
from pathlib import Path
from functools import lru_cache
import numpy as np
import onnx
from lxml import etree

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "ensembles"))
from ensemble_trace import _trees, HistGradientBoostingClassifier, RandomForestClassifier


def aligned(model, kind, path):
    trees = list(_trees(model))
    if path.suffix == ".onnx":
        (node,) = [
            a
            for a in onnx.load(path).graph.node
            if a.op_type == "TreeEnsembleClassifier"
        ]
        attr = {a.name: a for a in node.attribute}
        branches = np.concatenate([l >= 0 for l, *_ in trees])
        sizes = [len(l) for l, *_ in trees]
        assert np.array_equal(
            attr["nodes_treeids"].ints, np.repeat(np.arange(len(trees)), sizes)
        )
        assert np.array_equal(
            attr["nodes_nodeids"].ints, np.concatenate([np.arange(n) for n in sizes])
        )
        assert np.array_equal(
            attr["nodes_modes"].strings, np.where(branches, b"BRANCH_LEQ", b"LEAF")
        )
        for j, name in enumerate(("truenodeids", "falsenodeids", "featureids")):
            assert np.array_equal(
                np.asarray(attr["nodes_" + name].ints)[branches],
                np.concatenate([tree[j] for tree in trees])[branches],
            )
        return np.asarray(attr["nodes_values"].floats, dtype=float)[branches]
    assert path.suffix == ".pmml"
    fields = {}
    cuts = []

    def entries():
        for _, node in etree.iterparse(
            str(path), events=("end",), tag=("{*}DataField", "{*}TreeModel")
        ):
            if node.tag.endswith("DataField"):
                fields[node.get("name")] = node.get("dataType")
            else:
                yield node
                node.clear()

    for tree, (l, r, f, s, v) in zip(entries(), trees, strict=True):
        # The left predicates at one level encode a chain of right branches.
        # A regression tree may store its final right leaf as a parent score.
        root = tree.find("./{*}Node")
        assert root.find("./{*}True") is not None
        arr = np.full(len(l), np.nan)

        def walk(node, j):
            if kind == "HB" and l[j] >= 0:
                a, b = node.iterchildren(tag="{*}Node")
                for child, op in ((a, "lessOrEqual"), (b, "greaterThan")):
                    pred = child.find("./{*}SimplePredicate")
                    assert pred.get("operator") == op and pred.get(
                        "field"
                    ) == "x" + str(f[j])
                    t = float(pred.get("value"))
                    if child is a:
                        arr[j] = t
                    else:
                        assert t == arr[j]
                walk(a, l[j])
                walk(b, r[j])
                return
            for child in node.iterchildren(tag="{*}Node"):
                if child.find("./{*}True") is not None:
                    assert l[j] < 0 and child.find("./{*}Node") is None
                    return
                pred = child.find("./{*}SimplePredicate")
                assert (
                    l[j] >= 0
                    and pred is not None
                    and pred.get("operator") == "lessOrEqual"
                )
                assert pred.get("field") == "x" + str(f[j])
                arr[j] = float(pred.get("value"))
                walk(child, l[j])
                j = r[j]
            assert l[j] < 0

        walk(root, 0)
        assert np.array_equal(np.isfinite(arr), l >= 0)
        cuts.append(arr[l >= 0])
    assert all(
        fields["x" + str(i)] == ("double" if kind == "HB" else "float")
        for l, r, f, s, v in trees
        for i in set(f[l >= 0])
    )
    return np.concatenate(cuts)


@lru_cache(maxsize=1)
def kernel():
    with tempfile.TemporaryDirectory() as tmp:
        lib = tmp + "/paths.so"
        subprocess.run(
            [
                os.environ.get("CXX", "g++"),
                "-O3",
                "-std=c++17",
                "-ffp-contract=off",
                "-shared",
                "-fPIC",
                str(Path(__file__).with_name("routes.cpp")),
                "-o",
                lib,
            ],
            check=True,
        )
        fun = ctypes.CDLL(lib).routes
    fun.argtypes = [ctypes.c_int] * 3 + [ctypes.c_void_p] * 14
    fun.restype = None
    return fun


def multiple(model, x, cases, native):
    """cases maps a label to (effective input, flattened thresholds)."""
    n, d = x.shape
    k = len(cases)
    assert 0 < k <= 63 and n * d * k < 2**31
    forest = isinstance(model, RandomForestClassifier)
    hb = isinstance(model, HistGradientBoostingClassifier)
    v = np.ascontiguousarray(x if hb else x.astype("f").astype(float), dtype=float)
    bias = (
        0
        if forest
        else (
            model._baseline_prediction.item()
            if hb
            else model._raw_predict_init(x[:1]).item()
        )
    )
    w = np.ascontiguousarray(
        np.stack([a for a, b in cases.values()], axis=2), dtype=float
    )
    low, high = w.min(axis=2), w.max(axis=2)
    cuts = np.stack([b for a, b in cases.values()], axis=1)
    assert w.shape == (n, d, k) and np.isfinite(w).all() and np.isfinite(cuts).all()
    total = np.full((n, k + 1), bias, float)
    changes = np.zeros((n, k), dtype=np.uint8)
    run = kernel()
    pos = 0
    for l, r, f, s, val in _trees(model):
        branch = l >= 0
        t = np.zeros((len(s), k))
        end = pos + int(branch.sum())
        t[branch] = cuts[pos:end]
        pos = end
        arrays = (
            [v, w, low, high]
            + [np.ascontiguousarray(z, dtype=np.int64) for z in (l, r, f)]
            + [
                np.ascontiguousarray(z, dtype=float)
                for z in (s, t, t.min(axis=1), t.max(axis=1), val)
            ]
            + [total, changes]
        )
        run(n, d, k, *(a.ctypes.data for a in arrays))
    assert len(cuts) == pos
    p = (
        total / len(model.estimators_)
        if forest
        else np.column_stack(
            [model._loss.predict_proba(t.copy().reshape(n, 1))[:, 1] for t in total.T]
        )
    )
    np.testing.assert_allclose(p[:, 0], native, rtol=0, atol=2e-14)
    return {
        name: np.where(changes[:, i], p[:, 1 + i], native)
        for i, name in enumerate(cases)
    }


def rescore(model, x, w, thresholds, native):
    return multiple(model, x, {"joint": (w, thresholds)}, native)["joint"]


def unit():
    # Exact equality, adjacent values either side, zero and signed subnormals.
    s = np.array(
        [
            -2.0,
            -0.1,
            -1.0e-45,
            -np.nextafter(0.0, 1.0),
            0.0,
            np.nextafter(0.0, 1.0),
            1.0e-45,
            0.1,
            2.0,
        ]
    )
    close = lambda a: np.stack(
        [np.nextafter(a, -np.inf), a, np.nextafter(a, np.inf)], axis=1
    )
    run = kernel()
    count = 0
    for orig in s:
        left = np.array([1, -1, -1], dtype="int64")
        right = np.array([2, -1, -1], dtype="int64")
        feat = np.array([0, 0, 0], dtype="int64")
        v = close(np.array([orig])).reshape(3, 1)
        for cut in list(close(np.array([orig]))[0]) + [float(np.float32(orig))]:
            w = np.tile(close(np.array([cut])).reshape(1, 1, 3), (3, 1, 1))
            sums = np.zeros((3, 4))
            changed = np.zeros((3, 3), np.uint8)
            t = np.zeros((3, 3))
            t[0] = cut
            arrays = [
                v,
                w,
                w.min(2),
                w.max(2),
                left,
                right,
                feat,
                np.array([orig, 0.0, 0.0]),
                t,
                t.min(1),
                t.max(1),
                np.array([0.0, 0.0, 1.0]),
                sums,
                changed,
            ]
            run(3, 1, 3, *(a.ctypes.data for a in arrays))
            assert np.array_equal(sums[:, 0], v[:, 0] > orig)
            assert np.array_equal(sums[:, 1:], w[:, 0, :] > cut)
            assert np.array_equal(changed, (w[:, 0, :] > cut) != (v > orig))
            count += 9
    print(count, "branch checks passed")


if __name__ == "__main__":
    unit()
