"""Audit the standard ONNX alert changes for histogram boosting at a strict 0.50.

Run python onnx_paths.py --root ../ensembles from the figures directory after
prep.py and ensemble_fit.py. Use only locally generated joblib files. No row keys or
feature values are written. The audit is separate from record selection.
"""

import argparse
from pathlib import Path
import joblib
import numpy as np
import onnx
import onnxruntime as ort
import pandas as pd
from scipy.special import expit

# Same prepared column order as prep.py for SUPPORT2.
FEATURES = (
    "age meanbp wblc hrt resp temp pafi alb bili crea sod ph glucose bun urine".split()
)


def leaf(nodes, z, cuts):
    i = 0
    path = []
    while not nodes[i]["is_leaf"]:
        feature = int(nodes[i]["feature_idx"])
        take_left = z[feature] <= cuts[i]
        path.append((i, take_left))
        i = int(nodes[i]["left" if take_left else "right"])
    return i, path


def audit_fit(root, seed, row, p, q):
    stem = root / "cache" / "fitted" / f"Support_{seed}_HB"
    model = joblib.load(stem.with_suffix(".joblib")).steps[-1][1]
    with np.load(root / "cache" / f"Support_{seed}.npz") as a:
        x = a["X"][row]
    assert np.isfinite(x).all() and x.shape == (len(FEATURES),)
    xf = x.astype(np.float32).astype(float)
    original = model.predict_proba(pd.DataFrame([x], columns=model.feature_names_in_))[
        0, 1
    ]
    np.testing.assert_allclose(original, p, rtol=0, atol=2e-14)

    binary = stem.with_suffix(".onnx").read_bytes()
    options = ort.SessionOptions()
    options.intra_op_num_threads = options.inter_op_num_threads = 1
    runtime = ort.InferenceSession(binary, options, providers=["CPUExecutionProvider"])
    test = {runtime.get_inputs()[0].name: xf[None].astype(np.float32)}
    actual = float(runtime.run(None, test)[1][0, 1])
    assert actual == q

    (node,) = [
        n
        for n in onnx.load_model_from_string(binary).graph.node
        if n.op_type == "TreeEnsembleClassifier"
    ]
    a = {attr.name: onnx.helper.get_attribute_value(attr) for attr in node.attribute}
    assert a["classlabels_int64s"] == [0, 1] and set(a["class_ids"]) == {0}
    assert a["post_transform"] == b"LOGISTIC"
    wt = dict(
        zip(
            zip(a["class_treeids"], a["class_nodeids"], strict=True),
            a["class_weights"],
            strict=True,
        )
    )
    assert len(wt) == len(a["class_weights"])

    # Verify matching topology before using native indices with exported splits.
    def verify(name, expected, mask=None):
        arr = np.asarray(a["nodes_" + name][start:stop])
        if mask is not None:
            arr, expected = arr[mask], expected[mask]
        np.testing.assert_array_equal(arr, expected)

    source = np.full(4, model._baseline_prediction[0, 0], dtype=float)
    exported = float(a["base_values"][0])
    counts = np.zeros(3, dtype=int)
    changes = []
    start = 0
    for k, (tree,) in enumerate(model._predictors):
        nodes = tree.nodes
        stop = start + len(nodes)
        assert not nodes["is_categorical"].any()
        branch = nodes["is_leaf"] == 0
        old = nodes["num_threshold"]
        new = np.asarray(a["nodes_values"][start:stop], dtype=float)
        verify("treeids", np.full(len(nodes), k))
        verify("nodeids", np.arange(len(nodes)))
        verify("modes", np.where(branch, b"BRANCH_LEQ", b"LEAF"))
        for name, field in [
            ("truenodeids", "left"),
            ("falsenodeids", "right"),
            ("featureids", "feature_idx"),
        ]:
            verify(name, nodes[field], branch)
        # The middle two traversals separately vary inputs and thresholds.
        i, before = leaf(nodes, x, old)
        j, _ = leaf(nodes, xf, old)
        u, _ = leaf(nodes, x, new)
        v, after = leaf(nodes, xf, new)
        counts += [j != i, u != i, v != i]
        source += nodes["value"][[i, j, u, v]]
        exported += wt[k, v]
        if v != i:
            s = next(
                pos
                for (pos, b1), (other, b2) in zip(before, after)
                if pos == other and b1 != b2
            )
            f = int(nodes[s]["feature_idx"])
            gap = (x[f] - old[s]) / abs(np.spacing(old[s]))
            changes.append((f, float(gap), bool(xf[f] == new[s])))
            assert new[s] == float(np.float32(old[s]))
        start = stop
    assert start == len(a["nodes_values"]) and changes and len(changes) == counts[-1]
    native, replay, splits, joint = map(float, expit(source))
    reconstructed = float(expit(exported))
    np.testing.assert_allclose(native, p, rtol=0, atol=2e-14)
    # The independent accumulation of ONNX weights uses double precision.
    np.testing.assert_allclose(reconstructed, q, rtol=0, atol=1e-6)
    assert (reconstructed > 0.5) == (q > 0.5)
    if (root / "cache" / "trace" / (stem.name + ".npz")).exists():
        with np.load(root / "cache" / "trace" / (stem.name + ".npz")) as tr:
            np.testing.assert_allclose(
                replay, tr["sim_binary32"][row], rtol=0, atol=2e-14
            )
            assert counts[0] == tr["changes_binary32"][row]
    assert len(set((j, g) for j, g, _ in changes)) == 1
    f, gap, _ = changes[0]
    return dict(
        seed=seed,
        trees=len(model._predictors),
        changed_leaves=counts[2],
        replay_changed_leaves=counts[0],
        split_only_changed_leaves=counts[1],
        feature=FEATURES[f],
        first_gap64_steps=gap,
        tied_splits=sum(t for _, _, t in changes),
        native=p,
        input_replay=replay,
        rounded_splits_only=splits,
        joint=joint,
        onnx=q,
        reconstructed_onnx=reconstructed,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--root", type=Path, required=True, help="Ensemble study directory"
    )
    root = parser.parse_args().root
    rows = []
    for dataset in ["Breast", "Heart", "Diabetes", "Support"]:
        for seed in range(2028, 2058):
            name = root / "cache" / "fitted" / f"{dataset}_{seed}_HB.npz"
            with np.load(name) as a:
                p, q = a["native"], a["binary32"]
            for idx in np.flatnonzero((p > 0.50) != (q > 0.50)):
                assert dataset == "Support", "Unexpected cohort. Check fitted versions."
                rows.append(audit_fit(root, seed, idx, p[idx], q[idx]))
    assert len(rows) == 2, "Unexpected number of changed alerts. Check versions."
    output = Path(__file__).with_suffix(".csv")
    pd.DataFrame(rows).to_csv(output, index=False)
    print(output.read_text())


if __name__ == "__main__":
    main()
