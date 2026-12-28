"""Rescore both archived CART exports at six JSON precisions and two ONNX input precisions.

Run from the staged analysis directory with python single_trees/readers.py --workers 4.
Only the PMML input formatting and the ONNX input precision change.
"""

import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import io
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile, ZipInfo, ZIP_DEFLATED

for setting in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[setting] = "1"

import numpy as np
import pandas as pd
from pypmml import Model
from pypmml.base import PMMLContext

BASE = Path(__file__).resolve().parent

from score_exports import checked, groups, compare, onnx

PLACES = (4, 6, 8, 10, 12, 15)


def py_scores(model, df, digits):
    scores = []
    for j in range(0, len(df), 2000):
        block = df.iloc[j : j + 2000].to_json(
            orient="split", index=False, double_precision=digits
        )
        response = json.loads(model.call("predict", block))
        col = response["columns"].index("probability(1)")
        scores.append(np.asarray(response["data"], dtype=float)[:, col])
    return np.concatenate(scores)


def collect(models, numbers, jobs):
    records = {}
    PMMLContext.getOrCreate(java_opts=["-Xmx540m", "-XX:ActiveProcessorCount=1"])
    try:
        with ZipFile(models) as m, ZipFile(numbers) as n, TemporaryDirectory() as temp:
            path = Path(temp) / "tree.pmml"
            for stem, fits in jobs:
                first = fits[0][1]
                matrix = checked(n, f"{first['run']}/{stem}.npz", first["matrix_npz"])
                with np.load(io.BytesIO(matrix), allow_pickle=False) as arr:
                    x = np.ascontiguousarray(arr["X"])
                digest = hashlib.sha256(x.tobytes()).hexdigest()
                df = pd.DataFrame(x, columns=[f"x{i}" for i in range(x.shape[1])])
                x32 = x.astype(np.float32)
                x16 = x.astype(np.float16).astype(np.float32)
                if not np.isfinite(x16).all():
                    raise ValueError(f"Nonfinite binary16 input for {stem}")
                for key, row in fits:
                    if row["matrix"] != digest or row["n"] != len(x):
                        raise ValueError(f"Invalid matrix for {key}")
                    name = f"{row['run']}/{key}.npz"
                    data = checked(n, name, row["result_npz"])
                    path.write_bytes(checked(m, key + ".pmml", row["pmml"]))
                    model = Model.load(str(path))
                    binary = checked(m, key + ".onnx", row["onnx"])
                    results = {f"d{k}": py_scores(model, df, k) for k in PLACES}
                    results.update(onnx=onnx(binary, x32), half=onnx(binary, x16))
                    for label, a in results.items():
                        if (
                            a.shape != (len(x),)
                            or a.dtype != np.float64
                            or not np.isfinite(a).all()
                            or (a < 0).any()
                            or (a > 1).any()
                        ):
                            raise ValueError(f"Invalid scores for {key} {label}")
                    buf = io.BytesIO()
                    np.savez_compressed(buf, **results)
                    records[name] = buf.getvalue()
                print(stem, "both trees checked", flush=True)
    finally:
        PMMLContext.shutdown()
    return records


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=4, choices=range(1, 9))
    args = parser.parse_args()
    models = BASE.parent / "models.zip"
    numbers = BASE.parent / "numbers.zip"
    jobs = [
        (stem, [(key, row) for key, row in fits if row["model"] != "HGB"])
        for stem, fits in groups(models, numbers)
        if stem.endswith("_std")
    ]
    if len(jobs) != 120 or any(len(fits) != 2 for _, fits in jobs):
        raise ValueError("Expected two standardized CARTs per partition")
    results = {}
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        tasks = [
            pool.submit(collect, models, numbers, jobs[i :: args.workers])
            for i in range(args.workers)
        ]
        for task in tasks:
            results.update(task.result())
    if len(results) != 240:
        raise ValueError("Missing score arrays")
    with ZipFile(BASE / "predictions.zip", "w") as z:
        for name in sorted(results):
            z.writestr(ZipInfo(name), results[name], compress_type=ZIP_DEFLATED)
    print("Generated predictions for 240 CART fits. Run complete.py to verify the scores.")


if __name__ == "__main__":
    main()
