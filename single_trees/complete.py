"""Validate locally rebuilt score vectors and prepare the CART checks."""
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import sys
from zipfile import ZipFile, ZIP_DEFLATED

import numpy as np
from policy import choose, transport

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / "replay"))
from cart import traverse, pmml_cuts


def digest(values):
    return sha256(values.tobytes()).hexdigest()


def complete():
    reference = json.loads((HERE / "reference.json").read_text())
    temp = ROOT / "verified.zip"
    with (ZipFile(ROOT / "models.zip") as models, ZipFile(ROOT / "numbers.zip") as source,
          ZipFile(HERE / "predictions.zip") as scores, ZipFile(temp, "w", ZIP_DEFLATED) as out):
        rows = json.loads(source.read("manifest.json"))
        copied = set()
        for row in rows:
            short = f"{row['data']}_{row['seed']}_std"
            key = short + "_" + row["model"]
            matrix = row["run"] + "/" + short + ".npz"
            name = row["run"] + "/" + key + ".npz"
            if matrix not in copied:
                out.writestr(matrix, source.read(matrix))
                copied.add(matrix)
            with np.load(BytesIO(source.read(matrix))) as data:
                x = data["X"]
            with np.load(BytesIO(source.read(name))) as data:
                a = dict(data)
            expected = reference.pop(key)
            with np.load(BytesIO(scores.read(name))) as pred:
                assert {k: digest(pred[k]) for k in pred.files} == expected.pop("predictions"), key
                a.update(PMML=pred["d10"], ONNX=pred["onnx"])
            cuts = pmml_cuts(models.read(key + ".pmml"), a)
            a["pmleaf"] = traverse(a, transport(x, "d10"), cuts)
            a["batch20"] = choose(x, a, 0.20, 50, "combined")
            for k, value in expected.items():
                values = np.asarray(a[k], dtype="float64" if k == "native" else "int64")
                assert digest(values) == value, (key, k)
            buf = BytesIO()
            np.savez_compressed(buf, **a)
            out.writestr(name, buf.getvalue())
            row["result_npz"] = sha256(buf.getvalue()).hexdigest()
        assert not reference and len(copied) == 120
        out.writestr("manifest.json", json.dumps(rows, indent=1))
    temp.replace(ROOT / "numbers.zip")
    print("Matched all 1,920 CART score vectors and source, leaf and selection checks.")


if __name__ == "__main__":
    complete()
