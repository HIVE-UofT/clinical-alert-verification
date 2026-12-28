"""Audit the split thresholds written by ensemble_fit.py. Only load trusted local fits.

Per tree, compare the actual sequence of feature indices with the source
preorder before pairing thresholds. No thresholds are imputed for missing
nodes. The CSV reports a model/engine only when the full alignment succeeds.
"""

import argparse
import csv
import sys
import time
from pathlib import Path

import joblib
import numpy as np
import onnx
from lxml import etree

ROOT = Path(__file__).resolve().parent
FITS = ROOT / "cache" / "fitted"
OUT = ROOT / "results" / "splits.csv"
HEADER = (
    "data seed model engine nodes above1 above15 max_gap max_binary max_decimal".split()
)


def native(model, kind):
    """Internal-node features and thresholds, retaining each fitted tree's length."""
    if kind == "HB":
        for (tree,) in model._predictors:
            nodes = tree.nodes
            if nodes["is_categorical"].any():
                raise ValueError("Categorical split")
            branch = nodes["is_leaf"] == 0
            yield branch, nodes["feature_idx"][branch], nodes["num_threshold"][branch]
    else:
        for tree in np.ravel(model.estimators_):
            t = tree.tree_
            branch = t.children_left >= 0
            yield branch, t.feature[branch], t.threshold[branch]


def pmml_values(path, trees):
    # A flattened right branch is represented by its next sibling. Both
    # representations preserve the preorder of the left (<=) predicates.
    xml = etree.iterparse(str(path), events=("end",), tag="{*}TreeModel")
    values = []
    for (_, tree), (_, feat, _) in zip(xml, trees, strict=True):
        start = len(values)
        for pred in tree.iter("{*}SimplePredicate"):
            op = pred.get("operator")
            if op == "greaterThan":
                continue
            j = len(values) - start
            if (
                op != "lessOrEqual"
                or j >= len(feat)
                or pred.get("field") != f"x{feat[j]}"
            ):
                raise ValueError("PMML feature or operator mismatch")
            values.append(float(pred.get("value")))
        if len(values) - start != len(feat):
            raise ValueError("PMML tree has fewer predicates than source")
        tree.clear()
    return np.asarray(values)


def onnx_values(path, trees):
    (node,) = [
        n for n in onnx.load(path).graph.node if n.op_type == "TreeEnsembleClassifier"
    ]
    a = {x.name: x for x in node.attribute}
    branch = np.concatenate([b for b, _, _ in trees])
    sizes = [len(b) for b, _, _ in trees]
    if not (
        np.array_equal(a["nodes_treeids"].ints, np.repeat(np.arange(len(trees)), sizes))
        and np.array_equal(
            a["nodes_nodeids"].ints, np.concatenate([np.arange(n) for n in sizes])
        )
        and np.array_equal(
            a["nodes_modes"].strings, np.where(branch, b"BRANCH_LEQ", b"LEAF")
        )
        and np.array_equal(
            np.asarray(a["nodes_featureids"].ints)[branch],
            np.concatenate([f for _, f, _ in trees]),
        )
    ):
        raise ValueError("ONNX tree, node, operator or feature mismatch")
    return np.asarray(a["nodes_values"].floats, dtype=float)[branch]


def audit(key):
    data, seed, kind = key.split("_")
    stem = FITS / key
    model = joblib.load(stem.with_suffix(".joblib")).steps[-1][1]
    trees = list(native(model, kind))
    s = np.concatenate([q for _, _, q in trees])
    u = np.spacing(abs(s).astype("f")).astype(float)
    for engine, read in (("PMML", pmml_values), ("ONNX", onnx_values)):
        try:
            q = read(stem.with_suffix("." + engine.lower()), trees)
        except ValueError as exc:
            print(f"Excluded {key} {engine}: {exc}", file=sys.stderr, flush=True)
            continue
        if q.shape != s.shape or not np.isfinite(q).all():
            raise ValueError(f"Invalid threshold vector in {key}, {engine}")
        h = q.astype("f").astype(float)
        gap = abs(s - q) / u
        yield (
            data,
            seed,
            kind,
            engine,
            len(s),
            (gap > 1).sum(),
            (gap > 1.5).sum(),
            gap.max(initial=0),
            (abs(h - s) / u).max(initial=0),
            (abs(h - q) / u).max(initial=0),
        )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--follow", action="store_true", help="Wait for fits to finish")
    parser.add_argument(
        "--seed",
        type=int,
        help="Print one seed to stdout instead of writing splits.csv",
    )
    args = parser.parse_args()
    seeds = [args.seed] if args.seed is not None else range(2028, 2058)
    pending = {
        f"{d}_{s}_{m}"
        for s in seeds
        for d in ("Breast", "Heart", "Support", "Diabetes")
        for m in ("RF", "GB", "HB")
    }
    rows = []
    while pending:
        ready = sorted(k for k in pending if (FITS / f"{k}.npz").is_file())
        if not ready and not args.follow:
            raise FileNotFoundError(f"{len(pending)} fits pending. Run ensemble_fit.py first.")
        for k in ready:
            rows.extend(audit(k))
            pending.remove(k)
            if args.seed is None and (len(pending) % 12 == 0 or k == ready[-1]):
                with OUT.open("w", newline="") as f:
                    csv.writer(f).writerows([HEADER, *sorted(rows)])
                print(
                    len(pending),
                    "fits pending,",
                    len(rows),
                    "aligned model/engine pairs",
                    flush=True,
                )
        if not ready:
            time.sleep(10)
    if args.seed is not None:
        csv.writer(sys.stdout).writerows([HEADER, *sorted(rows)])


if __name__ == "__main__":
    main()
