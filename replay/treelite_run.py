"""Import trusted, locally fitted sklearn ensembles into Treelite and score with GTIL.

No held-out inputs or scores enter export. Each checkpoint is serialized to disk
and reloaded before its tree structure is aligned and its predictions obtained.
The study has only numerical features and finite, preprocessed test matrices.
"""
import argparse
import csv
import hashlib
from pathlib import Path

import joblib
import numpy as np
import sklearn
import treelite
from treelite import gtil
from treelite.sklearn import import_model

DEFAULT = Path(__file__).resolve().parent.parent / "ensembles"
WIRES = ("binary64", "binary32", "half")


def sha(data):
    return hashlib.sha256(data).hexdigest()


def original_trees(model, kind):
    if kind == "HB":
        for (tree,) in model._predictors:
            nodes = tree.nodes
            if nodes["is_categorical"].any():
                raise ValueError("Categorical split")
            left = np.where(nodes["is_leaf"], -1, nodes["left"].astype("int64"))
            yield left, nodes["right"], nodes["feature_idx"], nodes["num_threshold"], nodes["value"]
    else:
        for tree in np.ravel(model.estimators_):
            a = tree.tree_
            leaf = a.value[:, 0, 1] if kind == "RF" else a.value[:, 0, 0] * model.learning_rate
            yield a.children_left, a.children_right, a.feature, a.threshold, leaf


def alignment(model, target, kind):
    if target.num_feature != model.n_features_in_:
        raise ValueError("Feature count mismatch")
    if target.input_type != "float64" or target.output_type != "float64":
        raise ValueError("Unexpected numeric contract")
    if kind == "RF":
        bias = np.zeros(2)
    elif kind == "HB":
        bias = model._baseline_prediction.reshape(-1)
    else:
        bias = model._raw_predict_init(np.zeros((1, model.n_features_in_))).reshape(-1)
    np.testing.assert_array_equal(bias, target.get_header_accessor().get_field("base_scores"))
    extracted = []
    changes = leaves = leaf_changes = 0
    max_shift = max_leaf = 0.0
    for i, src in zip(range(target.num_tree), original_trees(model, kind), strict=True):
        left, right, feature, threshold, value = src
        internal = left != -1
        leaf = ~internal
        field = target.get_tree_accessor(i).get_field
        # In Treelite 4.8.1 numerical test nodes have type 1 and <= is opcode 3.
        if not (np.array_equal(field("node_type"), internal) and
                np.array_equal(field("cleft"), left) and
                np.array_equal(field("cright")[internal], right[internal]) and
                np.array_equal(field("split_index")[internal], feature[internal]) and
                np.all(field("cmp")[internal] == 3)):
            raise ValueError(f"Tree {i} is not aligned to source branch IDs")
        splits = field("threshold")[internal]
        if not np.isfinite(splits).all():
            raise ValueError("Nonfinite split")
        extracted.append(splits)
        gap = np.abs(splits - threshold[internal])
        changes += int(np.count_nonzero(gap))
        max_shift = max(max_shift, gap.max(initial=0))
        if kind == "RF":
            targets = field("leaf_vector").reshape(-1, 2)[:, 1]
        else:
            targets = field("leaf_value")[leaf]
        if targets.shape != value[leaf].shape or not np.isfinite(targets).all():
            raise ValueError("Leaf layout mismatch")
        gap = np.abs(targets - value[leaf])
        leaves += len(gap)
        leaf_changes += int(np.count_nonzero(gap))
        max_leaf = max(max_leaf, gap.max(initial=0))
    splits = np.concatenate(extracted)
    detail = dict(trees=target.num_tree, splits=len(splits), shifted=changes,
                  max_abs_shift=max_shift, leaves=leaves, changed_leaf_values=leaf_changes,
                  max_abs_leaf_change=max_leaf)
    return splits, detail


def predict(target, x, kind):
    # GTIL casts its input to the model's declared type. The rounded values in
    # the last two settings are promoted exactly back to binary64 in this call.
    values = {"binary64": x, "binary32": x.astype("f"), "half": x.astype("e").astype("f")}
    scores = {}
    for wire, matrix in values.items():
        if not np.isfinite(matrix).all():
            raise ValueError("Nonfinite input")
        raw = gtil.predict(target, matrix, nthread=1)
        nclass = 2 if kind == "RF" else 1
        if raw.shape != (len(x), 1, nclass) or raw.dtype != np.float64:
            raise ValueError("Unexpected output shape or dtype")
        if not np.isfinite(raw).all() or (raw < -1e-12).any() or (raw > 1+1e-12).any():
            raise ValueError("Invalid probability")
        if nclass == 2:
            np.testing.assert_allclose(raw.sum(axis=2), 1, rtol=0, atol=1e-12)
        scores[wire] = raw[:, 0, -1].copy()
    return scores


def run(root, out):
    if treelite.__version__ != "4.8.1" or sklearn.__version__ != "1.8.0":
        raise RuntimeError("Use Treelite 4.8.1 and scikit-learn 1.8.0")
    cache = root / "cache"
    dest = out / "models"
    dest.mkdir(exist_ok=True, parents=True)
    with (root / "reference_hashes.csv").open() as tab:
        hashes = {f"{r['data']}_{r['seed']}": r["matrix"] for r in csv.DictReader(tab)}
    if len(hashes) != 120:
        raise ValueError("Expected 120 partitions")
    rows = []
    for part in sorted(hashes):
        for kind in ("RF", "GB", "HB"):
            key = f"{part}_{kind}"
            source = joblib.load(cache / "fitted" / (key + ".joblib")).steps[-1][1]
            if not np.array_equal(source.classes_, [0, 1]):
                raise ValueError("Unexpected classes")
            binary = import_model(source).serialize_bytes()
            checkpoint = dest / (key + ".tl")
            checkpoint.write_bytes(binary)
            target = treelite.Model.deserialize_bytes(checkpoint.read_bytes())
            if target.serialize_bytes() != binary:
                raise RuntimeError("Serialization round trip failed")
            splits, detail = alignment(source, target, kind)
            with np.load(cache / (part + ".npz")) as orig:
                x = orig["X"]
            if x.dtype != np.float64 or sha(x.tobytes()) != hashes[part]:
                raise ValueError("Test matrix mismatch")
            scores = predict(target, x, kind)
            np.savez_compressed(out / (key + ".npz"), splits=splits, **scores)
            rows.append(dict(key=key, treelite=treelite.__version__, sklearn=sklearn.__version__,
                             artifact_sha256=sha(binary), input_type=target.input_type,
                             output_type=target.output_type, **detail, N=len(x),
                             **{wire+"_sha256": sha(scores[wire].tobytes()) for wire in WIRES}))
        print(part, len(rows), flush=True)
    with (out / "manifest.csv").open("w", newline="") as table:
        writer = csv.DictWriter(table, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=DEFAULT)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    run(args.root, args.out)
