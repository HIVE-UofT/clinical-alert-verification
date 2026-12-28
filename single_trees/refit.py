"""Use the four preprocessed test matrices for CART replay or re-export.

Run within a clean working copy. The root script supplies the prepared data
and creates a separate location for each rebuild.
"""

import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
import hashlib
import io
import json
from pathlib import Path
import tempfile
from zipfile import ZIP_DEFLATED, ZipFile
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / "ensembles" / "cache"


def sha(content):
    return hashlib.sha256(content).hexdigest()


def start():
    global exporter
    import jpype
    import sklearn2pmml

    jpype.startJVM(
        "-Xmx445m",
        "-XX:ActiveProcessorCount=1",
        "-XX:+UseSerialGC",
        classpath=sklearn2pmml._classpath([]),
    )
    exporter = jpype.JClass("com.sklearn2pmml.Main")


def fit(meta):
    import joblib
    from sklearn.tree import DecisionTreeClassifier
    from sklearn2pmml.pipeline import PMMLPipeline
    from skl2onnx import to_onnx
    from coverage_rules import coverage, structural

    short = f"{meta['data']}_{meta['seed']}"
    stem = f"{short}_std_{meta['model']}"
    with np.load(CACHE / f"{short}.npz") as data:
        x, y, test = data["train"], data["y"], data["X"]
    assert sha(test.tobytes()) == meta["matrix"]
    cols = [f"x{i}" for i in range(x.shape[1])]
    train, frame = pd.DataFrame(x, columns=cols), pd.DataFrame(test, columns=cols)
    size = {"Tree": 1, "Leaf20": 20}[meta["model"]]
    tree = DecisionTreeClassifier(random_state=1, min_samples_leaf=size)
    pipe = PMMLPipeline([("model", tree)]).fit(train, pd.Series(y, name="label"))
    assert list(tree.classes_) == [0, 1]
    t = tree.tree_
    split, visits = structural(tree, frame)
    leaf = tree.apply(frame)
    distinct, edge = coverage(visits, leaf)
    arrays = dict(
        left=t.children_left,
        right=t.children_right,
        feature=t.feature,
        threshold=t.threshold,
        positive=t.value[:, 0, 1],
        native=tree.predict_proba(frame)[:, 1],
        leaf=leaf,
        distinct=distinct,
        edge=edge,
        split=split,
    )
    buf = io.BytesIO()
    np.savez_compressed(buf, **arrays)
    obj = to_onnx(
        tree, x[:1].astype("f"), options={id(tree): {"zipmap": False}}, target_opset=17
    )
    assert [
        list(a.ints)
        for node in obj.graph.node
        for a in node.attribute
        if a.name == "classlabels_int64s"
    ] == [[0, 1]]
    with tempfile.TemporaryDirectory() as td:
        directory = Path(td)
        pkl = directory / "cart.joblib"
        joblib.dump(pipe, pkl)
        pm = directory / "cart.pmml"
        exporter.main(["--pkl-input", str(pkl), "--pmml-output", str(pm)])
        return stem, pm.read_bytes(), obj.SerializeToString(), buf.getvalue()


def build(workers):
    data = pd.read_csv(ROOT / "ensembles/reference_hashes.csv")
    rows = [dict(r, mode="std", model=model, opsets=["ai.onnx.ml:1","core:17"],
                 run="transfer" if r["data"] == "Support" else "next")
            for r in data.to_dict("records") for model in ("Leaf20", "Tree")]
    assert len(rows) == 240
    with ZipFile(ROOT / "numbers.zip", "x", compression=ZIP_DEFLATED) as out, ZipFile(
        ROOT / "models.zip", "x", compression=ZIP_DEFLATED
    ) as z:
        matrix = {}
        for meta in rows:
            short = f"{meta['data']}_{meta['seed']}"
            name = f"{meta['run']}/{short}_std.npz"
            if name not in matrix:
                with np.load(CACHE / (short + ".npz")) as data:
                    x = data["X"]
                assert sha(x.tobytes()) == meta["matrix"]
                buf = io.BytesIO()
                np.savez(buf, X=np.asfortranarray(x))
                matrix[name] = sha(buf.getvalue())
                out.writestr(name, buf.getvalue())
            meta["matrix_npz"] = matrix[name]
        assert len(matrix) == 120
        with ProcessPoolExecutor(max_workers=workers, initializer=start) as pool:
            for i, (row, (stem, pm, onnx, raw)) in enumerate(
                zip(rows, pool.map(fit, rows), strict=True), 1
            ):
                z.writestr(stem + ".pmml", pm)
                z.writestr(stem + ".onnx", onnx)
                out.writestr(row["run"]+"/"+stem+".npz", raw)
                row.update(pmml=sha(pm), onnx=sha(onnx), result_npz=sha(raw))
                if i % 20 == 0:
                    print(i, "CART fits exported", flush=True)
        manifest = io.StringIO()
        fields = "data seed mode model n positives pmml onnx matrix opsets".split()
        w = csv.DictWriter(manifest, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
        z.writestr("manifest.csv", manifest.getvalue())

        out.writestr("manifest.json", json.dumps(rows, indent=1))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=2)
    build(parser.parse_args().workers)
