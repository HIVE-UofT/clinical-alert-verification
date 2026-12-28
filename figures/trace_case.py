"""Trace the largest PMML change among switched alerts in one diabetes forest.

Run after the ensemble fit step. Use only locally trained, trusted joblib files.
The output contains model quantities and one standardized split, with no row IDs
or raw records. The supplementary reader check needs the same JVM as ensemble_fit.py.
"""

import argparse
import csv
import json
import xml.etree.ElementTree as ET
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

HOME = Path(__file__).resolve().parent


def write(path, rows):
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def pmml_path(node, w):
    """Flattened PMML right branches appear as the next test at the same level."""
    tests = []
    while True:
        for child in node.findall("{*}Node"):
            pred = child.find("{*}SimplePredicate")
            if pred is None:
                assert child.find("{*}True") is not None
                node = child
                break
            assert pred.get("operator") == "lessOrEqual"
            j = int(pred.get("field")[1:])
            split = float(pred.get("value"))
            left = bool(w[j] <= split)
            tests.append((j, split, left))
            if left:
                node = child
                break
        else:
            pos = node.find("{*}ScoreDistribution[@value='1']")
            return tests, float(pos.get("recordCount")) / float(node.get("recordCount"))


def trace_trees(forest, xml, v, w):
    segmentation = xml.find(".//{*}Segmentation")
    assert segmentation.get("multipleModelMethod") == "average"
    segs = segmentation.findall("{*}Segment")
    n = len(segs)
    assert n == len(forest.estimators_) == 100
    rows, divergences = [], set()
    for i, (model, seg) in enumerate(zip(forest.estimators_, segs, strict=True), 1):
        assert int(seg.get("id")) == i and float(seg.get("weight", 1)) == 1
        tree = model.tree_
        native_leaf = model.apply(v[None, :])[0]
        old = float(tree.value[native_leaf, 0, 1])
        tests, new = pmml_path(seg.find("{*}TreeModel/{*}Node"), w)
        node, depth = 0, None
        for level, (j, split, left) in enumerate(tests):
            assert tree.feature[node] == j
            s = float(tree.threshold[node])
            if depth is None and left != (v[j] <= s):
                divergences.add((j, s, split))
                depth = level
            node = tree.children_left[node] if left else tree.children_right[node]
        assert tree.children_left[node] == -1
        assert (depth is not None) == (node != native_leaf)
        assert abs(tree.value[node, 0, 1] - new) < 1e-12
        rows.append(
            dict(
                tree=i,
                native=old,
                pmml=new,
                native_contribution=old / n,
                pmml_contribution=new / n,
                delta=(new - old) / n,
                changed=int(depth is not None),
                depth=depth,
            )
        )
    assert len(divergences) == 1
    return rows, divergences.pop()


def probe(path, payload, j, s, xml_split, old, new):
    """Use the actual reader while holding all other transmitted values fixed."""
    from pypmml import Model
    from pypmml.base import PMMLContext

    row = payload["data"][0]
    values = dict(
        native_split=s,
        below_pmml_split=float(np.nextafter(xml_split, -np.inf)),
        pmml_split=xml_split,
        above_pmml_split=float(np.nextafter(xml_split, np.inf)),
        transmitted=row[j],
    )
    payload["data"] = [row[:j] + [z] + row[j + 1 :] for z in values.values()]
    PMMLContext.getOrCreate(java_opts=["-Xmx480m", "-XX:ActiveProcessorCount=1"])
    try:
        reader = Model.load(str(path))
        result = json.loads(reader.call("predict", json.dumps(payload)))
        col = result["columns"].index("probability(1)")
        scores = [r[col] for r in result["data"]]
    finally:
        PMMLContext.shutdown()
    np.testing.assert_allclose(scores, [old, old, old, new, new], atol=1e-13, rtol=0)
    return [
        dict(probe=label, value=z, pmml_score=score)
        for (label, z), score in zip(values.items(), scores, strict=True)
    ]


def main(root, out, reader_check):
    key = "Diabetes_2028_RF"
    stem = root / "cache" / "fitted" / key
    with np.load(stem.with_suffix(".npz")) as scores:
        p, q = scores["native"], scores["d10"]
    changed = np.flatnonzero((p > 0.5) != (q > 0.5))
    i = changed[np.argmax(abs(q[changed] - p[changed]))]
    with np.load(root / "cache" / "Diabetes_2028.npz") as data:
        x = data["X"][i]
    v = x.astype(np.float32).astype(float)
    frame = pd.DataFrame([x], columns=[f"x{k}" for k in range(len(x))])
    payload = json.loads(
        frame.to_json(orient="split", index=False, double_precision=10)
    )
    w = np.array(payload["data"][0])
    model = joblib.load(stem.with_suffix(".joblib")).steps[-1][1]
    pmml = stem.with_suffix(".pmml")
    trees, (j, s, exported_s) = trace_trees(model, ET.parse(pmml), v, w)
    n_changed = sum(r["changed"] for r in trees)
    assert j == 6 and v[j] == s and s < exported_s < w[j]
    assert n_changed == 18 and all(r["delta"] > 0 for r in trees if r["changed"])
    assert all(abs(r["delta"]) < 1e-14 for r in trees if not r["changed"])
    tests = [
        sum(r[key] for r in trees)
        for key in ("native_contribution", "pmml_contribution", "delta")
    ]
    np.testing.assert_allclose(tests, [p[i], q[i], q[i] - p[i]], atol=1e-13, rtol=0)
    step = float(np.spacing(np.float32(abs(s))))
    # x6 is the seventh variable in the diabetes matrix prepared by prep.py.
    split = dict(
        feature="number_inpatient",
        x=x[j],
        v=v[j],
        w=w[j],
        s=s,
        exported_s=exported_s,
        spacing=step,
        native_score=p[i],
        pmml_score=q[i],
        changed_trees=n_changed,
    )
    out.mkdir(parents=True, exist_ok=True)
    write(out / "forest_trees.csv", trees)
    write(out / "forest_split.csv", [split])
    if reader_check:
        write(
            out / "forest_probe.csv", probe(pmml, payload, j, s, exported_s, p[i], q[i])
        )


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--root",
        type=Path,
        default=HOME.parent / "ensembles",
        help="Ensemble analysis directory containing cache/fitted",
    )
    ap.add_argument("--out", type=Path, default=HOME)
    ap.add_argument("--skip-probe", action="store_true")
    args = ap.parse_args()
    main(args.root.resolve(), args.out, not args.skip_probe)
