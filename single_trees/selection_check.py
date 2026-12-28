"""Reconstruct single-tree aware-policy counts independently of policy.py and evaluate.py.

Run from analysis with python single_trees/selection_check.py. Uses the prepared matrices
and source nodes in numbers.zip, and the recorded scores in single_trees/predictions.zip.
It checks selection counts. See audit.py for the probability and alert audits.
"""

from collections import defaultdict
from io import BytesIO
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parent
BUDGETS = (5, 10, 20, 30, 40, 50, 60, 70, 80, 90, 100)
WIRES = ("d4", "d6", "d8", "d10", "d12", "d15", "binary32", "half")
FIT = ["data", "seed", "model", "wire"]
KEY = FIT + ["t", "inclusive", "B"]
FIELDS = ["N", "D", "S", "F", "a", "c", "h"]


def content(z, name, fields):
    with np.load(BytesIO(z.read(name)), allow_pickle=False) as arr:
        return {field: arr[field] for field in fields}


def transmitted(x, fmt):
    """Use the scoring client's actual block sizes, names and JSON structure."""
    if fmt == "binary32":
        return x.astype(np.float32).astype(np.float64)
    if fmt == "half":
        return x.astype(np.float16).astype(np.float32).astype(np.float64)
    writer = pd.DataFrame(x, columns=["x%d" % j for j in range(x.shape[1])])
    result = np.empty_like(x, dtype=float)
    for i in range(0, len(x), 2000):
        block = writer.iloc[i : i + 2000].to_json(
            orient="split", index=False, double_precision=int(fmt[1:])
        )
        result[i : i + 2000] = json.loads(block)["data"]
    return result


def walk(tree, values, save_path=False):
    """Traverse stored nodes with binary64 comparisons, recording visited pairs."""
    left = tree["left"]
    node = np.zeros(len(values), dtype=int)
    rows, nodes = [], []
    while True:
        active = np.flatnonzero(left[node] != -1)
        if not active.size:
            break
        here = node[active]
        if save_path:
            rows.append(active)
            nodes.append(here)
        right = values[active, tree["feature"][here]] > tree["threshold"][here]
        node[active] = left[here]
        node[active[right]] = tree["right"][here[right]]
    if save_path:
        assert np.array_equal(node, tree["leaf"])
        return np.concatenate(rows), np.concatenate(nodes)
    return tree["positive"][node]


def source_path(tree, v):
    rows, nodes = walk(tree, v, save_path=True)
    cols = tree["feature"][nodes]
    splits = tree["threshold"][nodes]
    f = np.abs(splits).astype(np.float32)
    spacing = np.nextafter(f, np.float32(np.inf)).astype(float) - f.astype(float)
    x32 = v[rows, cols]
    return rows, cols, x32, np.abs(x32 - splits), spacing


def flagged(path, w):
    rows, cols, v, distance, spacing = path
    close = distance <= np.abs(v - w[rows, cols]) + spacing
    return np.bincount(rows[close], minlength=len(w)) > 0


def priorities(p, replay, binary_out, t, op, near):
    """Pick the first distinct input and output witnesses in source row order."""
    native = op(p, t)
    input_rows = np.flatnonzero(op(replay, t) != native)
    forced = input_rows[:1].tolist()
    if binary_out:
        rounded = p.astype(np.float32).astype(float)
        candidates = op(rounded, t) != native
        candidates[forced] = False
        if np.any(candidates):
            forced.append(int(np.argmax(candidates)))
    pool = near.copy()
    pool[forced] = False
    return forced, pool, input_rows


def tables():
    selected = []
    for part in pd.read_csv(
        ROOT / "results/policies.csv.gz",
        chunksize=50000,
        usecols=KEY + ["rule"] + FIELDS,
    ):
        selected.append(part.loc[part.rule == "aware", KEY + FIELDS])
    rows = pd.concat(selected).set_index(KEY, verify_integrity=True)
    near = pd.read_csv(ROOT / "results/flags.csv").set_index(FIT, verify_integrity=True)
    return rows.T.to_dict("list"), near.near.to_dict()


def main():
    if not __debug__:
        raise SystemExit("Enable Python assertions for this audit.")
    expected, sizes = tables()
    source_fields = (
        "left",
        "right",
        "feature",
        "threshold",
        "positive",
        "native",
        "leaf",
    )
    pools = affected = verified = 0
    sensitivity = []
    with (
        ZipFile(ROOT.parent / "numbers.zip") as src,
        ZipFile(ROOT / "predictions.zip") as obs,
    ):
        by_matrix = defaultdict(list)
        for name in obs.namelist():
            by_matrix[name.rsplit("_", 1)[0] + ".npz"].append(name)
        assert len(by_matrix) == 120
        for matrix, names in sorted(by_matrix.items()):
            assert len(names) == 2
            x = content(src, matrix, ["X"])["X"]
            v = x.astype(np.float32).astype(float)
            cases = []
            for name in names:
                data, seed, mode, model = Path(name).stem.split("_")
                assert mode == "std" and model in ("Leaf20", "Tree")
                tree = content(src, name, source_fields)
                assert np.array_equal(tree["positive"][tree["leaf"]], tree["native"])
                scores = content(
                    obs, name, ["onnx" if k == "binary32" else k for k in WIRES]
                )
                cases.append(
                    ((data, int(seed), model), tree, source_path(tree, v), scores)
                )
            for wire in WIRES:
                w = transmitted(x, wire)
                assert np.isfinite(w).all()
                for key, tree, path, scores in cases:
                    p = tree["native"]
                    near = flagged(path, w)
                    assert near.sum() == sizes.pop(key + (wire,))
                    replay = walk(tree, w)
                    for t in (0.2, 0.35, 0.5):
                        for inc, op in enumerate((np.greater, np.greater_equal)):
                            pools += 1
                            fixed, pool, candidates = priorities(
                                p, replay, wire in ("binary32", "half"), t, op, near
                            )
                            # The exported score enters only after selection.
                            q = scores["onnx" if wire == "binary32" else wire]
                            changed = op(p, t) != op(q, t)
                            if not changed.any():
                                continue
                            affected += 1
                            if (
                                wire == "d10"
                                and t == 0.5
                                and not inc
                                and candidates.size
                            ):
                                chosen = changed[candidates]
                                sensitivity.append(
                                    (chosen[0], chosen[-1], chosen.mean())
                                )
                            s = int(pool.sum())
                            f = int((pool & changed).sum())
                            d = int(changed.sum())
                            h = int(changed[fixed].sum())
                            for b in BUDGETS:
                                k = key + (wire, t, inc, b)
                                a = min(s, (4 * b) // 5 - len(fixed))
                                counts = [len(v), d, s, f, a, len(fixed), h]
                                saved = expected.pop(k)
                                assert saved == counts, (k, saved, counts)
                                verified += 1
    assert not expected and not sizes
    assert (pools, affected, verified) == (11520, 4625, 50875)
    print(
        f"Verified {verified:,} aware selection rows. {affected:,} of {pools:,} pools affected."
    )
    first, last, rate = np.asarray(sensitivity).T
    mixed = ((rate > 0) & (rate < 1)).sum()
    print(
        f"d10 strict 0.50 diagnostic: {len(rate)} affected pools with input candidates, "
        f"{mixed} with both changed and unchanged decisions among candidates."
    )
    print(
        f"First input witness found a change in {first.sum():.0f}, last in {last.sum():.0f}, "
        f"expected count for a uniform candidate {rate.sum():.2f}."
    )


if __name__ == "__main__":
    main()
