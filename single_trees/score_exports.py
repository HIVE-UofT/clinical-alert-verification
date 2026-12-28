"""Validate the two archives and evaluate the positive class on CPU."""

from collections import defaultdict
import csv
import hashlib
import io
import json
from zipfile import ZipFile
import numpy as np
import onnxruntime as ort


def checked(z, name, digest):
    content = z.read(name)
    if hashlib.sha256(content).hexdigest() != digest:
        raise ValueError(f"Checksum mismatch for {name}")
    return content


def index(rows):
    out = {}
    for row in rows:
        key = "_".join(str(row[k]) for k in ("data", "seed", "mode", "model"))
        if key in out:
            raise ValueError(f"Repeated key {key}")
        out[key] = row
    return out


def groups(models, numbers):
    with ZipFile(models) as m, ZipFile(numbers) as n:
        for z in (m, n):
            if len(z.namelist()) != len(set(z.namelist())):
                raise ValueError(f"Duplicate members in {z.filename}")
        model = index(csv.DictReader(io.StringIO(m.read("manifest.csv").decode())))
        evidence = index(json.loads(n.read("manifest.json")))
    expected = {
        f"{dataset}_{seed}_std_{kind}"
        for dataset in ("Heart", "Breast", "Diabetes", "Support")
        for seed in range(2028, 2058)
        for kind in ("Tree", "Leaf20")
    }
    if model.keys() != expected or evidence.keys() != expected:
        raise ValueError("Expected the same 240 fitted models in both archives")
    work = defaultdict(list)
    for key in sorted(expected):
        r = evidence[key]
        if any(model[key][f] != str(r[f]) for f in ("pmml", "onnx", "matrix", "n")):
            raise ValueError(f"Inconsistent archive manifests for {key}")
        work[key.rsplit("_", 1)[0]].append((key, r))
    return list(work.items())


def onnx(content, x):
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = opts.inter_op_num_threads = 1
    session = ort.InferenceSession(content, opts, providers=["CPUExecutionProvider"])
    _, prob = session.run(None, {session.get_inputs()[0].name: x})
    if prob.shape != (len(x), 2) or not np.allclose(prob.sum(axis=1), 1, atol=1e-5):
        raise ValueError("Invalid ONNX probability matrix")
    return prob[:, 1].astype(float)


def compare(key, engine, result, expected, n):
    if result.shape != (n,) or expected.shape != (n,) or not np.isfinite(result).all():
        raise ValueError(f"{key} {engine}: invalid scores or length")
    bad = np.flatnonzero(result != expected)
    if len(bad):
        i = bad[0]
        raise ValueError(
            f"{key} {engine}: {len(bad)} mismatches. At position {i} "
            f"got {result[i]:.17g}, expected {expected[i]:.17g}"
        )
