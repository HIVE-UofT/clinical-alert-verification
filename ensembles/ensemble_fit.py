"""Fit once. Export the classifier and score held-out data at all eight numerical settings."""

from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import os, time, argparse, hashlib, json, joblib, numpy as np, pandas as pd, sys
import jpype, sklearn2pmml, onnxruntime as ort
from sklearn.ensemble import (
    GradientBoostingClassifier,
    RandomForestClassifier,
    HistGradientBoostingClassifier,
)
from sklearn2pmml.pipeline import PMMLPipeline
from skl2onnx import to_onnx
from pypmml import Model
from pypmml.base import PMMLContext

base = Path(__file__).resolve().parent
cache = base / "cache"
DIR = cache / "fitted"
DIR.mkdir(exist_ok=True, parents=True)
KEYS = [
    f"{data}_{s}_{kind}"
    for data in ("Breast", "Heart", "Support", "Diabetes")
    for s in range(2028, 2058)
    for kind in ("RF", "GB", "HB")
]


def jobs():
    return [
        f"{data}_{s}_{kind}"
        for s in range(2028, 2058)
        for data in ("Breast", "Heart", "Support", "Diabetes")
        for kind in ("RF", "GB", "HB")
    ]


def classifier(kind):
    return {
        "RF": RandomForestClassifier(
            n_estimators=100, max_depth=10, random_state=1, n_jobs=1
        ),
        "GB": GradientBoostingClassifier(n_estimators=100, max_depth=3, random_state=1),
        "HB": HistGradientBoostingClassifier(random_state=0),
    }[kind]


def save(p, **kw):
    t = p.with_suffix(".inprogress")
    with t.open("wb") as stream:
        np.savez_compressed(stream, **kw)
    t.replace(p)


def fit_one(key, exporter):
    dest = DIR / key
    t = time.perf_counter()
    data, seed, kind = key.split("_")
    with np.load(cache / f"{data}_{seed}.npz") as a:
        train, x, y = a["train"], a["X"], a["y"]
    fields = [f"x{i}" for i in range(x.shape[1])]
    test = pd.DataFrame(x, columns=fields)
    model = classifier(kind)
    pipe = PMMLPipeline([("model", model)]).fit(
        pd.DataFrame(train, columns=fields), pd.Series(y, name="label")
    )
    assert list(model.classes_) == [0, 1]
    p = model.predict_proba(test)[:, 1]
    joblib.dump(pipe, dest.with_suffix(".joblib"))
    tfit = time.perf_counter()
    proto = to_onnx(
        model,
        train[:1].astype(np.float32),
        options={id(model): {"zipmap": False}},
        target_opset=17,
    )
    assert [
        list(a.ints)
        for node in proto.graph.node
        for a in node.attribute
        if a.name == "classlabels_int64s"
    ] == [[0, 1]]
    binary = proto.SerializeToString()
    dest.with_suffix(".onnx").write_bytes(binary)
    sess_opt = ort.SessionOptions()
    sess_opt.intra_op_num_threads = sess_opt.inter_op_num_threads = 1
    session = ort.InferenceSession(binary, sess_opt, providers=["CPUExecutionProvider"])
    scores = {"native": p}
    for wire, xx in [("binary32", x.astype("f")), ("half", x.astype("e").astype("f"))]:
        assert np.isfinite(xx).all()
        out = session.run(None, {session.get_inputs()[0].name: xx})[1]
        assert (
            out.shape == (len(x), 2)
            and np.isfinite(out).all()
            and np.allclose(out.sum(axis=1), 1, atol=1e-5)
        )
        scores[wire] = out[:, 1].astype(float)
    ton = time.perf_counter()
    path = dest.with_suffix(".pmml")
    exporter.main(
        ["--pkl-input", str(dest.with_suffix(".joblib")), "--pmml-output", str(path)]
    )
    reader = Model.load(str(path))
    tpm = time.perf_counter()
    for d in (10, 4, 6, 8, 12, 15):
        blocks = []
        for i in range(0, len(x), 2000):
            query = test.iloc[i : i + 2000].to_json(
                orient="split", index=False, double_precision=d
            )
            ans = json.loads(reader.call("predict", query))
            blocks.append(
                np.array(ans["data"], dtype=float)[
                    :, ans["columns"].index("probability(1)")
                ]
            )
        scores[f"d{d}"] = np.concatenate(blocks)
    for k, u in scores.items():
        assert (
            u.shape == p.shape
            and np.isfinite(u).all()
            and u.min() >= -1e-5
            and u.max() <= 1 + 1e-5
        ), (key, k, u.min(), u.max())
    assert np.array_equal(p, model.predict_proba(test)[:, 1])
    elapsed = time.perf_counter() - tpm
    tree_count = model.n_iter_ if kind == "HB" else model.n_estimators
    info = dict(
        key=key,
        N=len(p),
        trees=int(tree_count),
        features=x.shape[1],
        pmml=hashlib.sha256(path.read_bytes()).hexdigest(),
        onnx=hashlib.sha256(binary).hexdigest(),
        matrix=hashlib.sha256(x.tobytes()).hexdigest(),
        native=hashlib.sha256(np.ascontiguousarray(p).tobytes()).hexdigest(),
    )
    dest.with_suffix(".json").write_text(json.dumps(info))
    save(dest.with_suffix(".npz"), **scores)
    print(
        key,
        "fit/onnx/export/PMscore",
        *(round(k, 2) for k in (tfit - t, ton - tfit, tpm - ton, elapsed)),
        flush=True,
    )


def start():
    global exporter
    opts = ["-Xmx445m", "-XX:ActiveProcessorCount=1", "-XX:+UseSerialGC"]
    jpype.startJVM(*opts, classpath=sklearn2pmml._classpath([]))
    exporter = jpype.JClass("com.sklearn2pmml.Main")
    PMMLContext.getOrCreate(java_opts=opts)


def run(key):
    if (DIR / f"{key}.npz").exists():
        return
    fit_one(key, exporter)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--only", nargs="+")
    args = parser.parse_args()
    todo = [k for k in (args.only or jobs()) if not (DIR / f"{k}.npz").exists()]
    print("Fits pending", len(todo), flush=True)
    with ProcessPoolExecutor(max_workers=args.workers, initializer=start) as pool:
        for answer in pool.map(run, todo):
            pass
