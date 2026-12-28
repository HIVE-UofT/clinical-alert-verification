"""Check threshold encodings from both actual file types. This is an audit only."""

from pathlib import Path
from zipfile import ZipFile
import xml.etree.ElementTree as et
from io import BytesIO
import numpy as np, onnx, csv

base = Path(__file__).resolve().parent


def audit():
    with (
        ZipFile(base.parent / "models.zip") as m,
        ZipFile(base.parent / "numbers.zip") as n,
        (base / "results" / "thresholds.csv").open("w") as f,
    ):
        w = csv.writer(f)
        w.writerow(
            "data seed model engine nodes above1 above15 max_gap max_binary max_decimal".split()
        )
        for k in sorted(n.namelist()):
            if not (k.endswith(("_std_Tree.npz", "_std_Leaf20.npz"))):
                continue
            key = Path(k).stem
            data, seed, mode, kind = key.split("_")
            with np.load(BytesIO(n.read(k))) as a:
                inside = a["left"] >= 0
                s = a["threshold"][inside]
                feat = a["feature"][inside]
            u = np.spacing(abs(s).astype("f")).astype(float)
            pred = et.fromstring(m.read(key + ".pmml")).findall(".//{*}SimplePredicate")
            assert all(x.get("operator") == "lessOrEqual" for x in pred)
            assert [x.get("field") for x in pred] == ["x" + str(j) for j in feat]
            pm = np.array([float(x.get("value")) for x in pred])
            att = {
                q.name: q
                for q in onnx.load_model_from_string(m.read(key + ".onnx"))
                .graph.node[0]
                .attribute
            }
            assert np.array_equal(att["nodes_nodeids"].ints, np.arange(len(inside)))
            assert np.array_equal(np.array(att["nodes_featureids"].ints)[inside], feat)
            assert set(np.array(att["nodes_modes"].strings)[inside]) == {b"BRANCH_LEQ"}
            for engine, q in [
                ("PMML", pm),
                ("ONNX", np.array(att["nodes_values"].floats)[inside]),
            ]:
                gap = abs(s - q) / u
                h = q.astype("f").astype(float)
                w.writerow(
                    [
                        data,
                        seed,
                        kind,
                        engine,
                        len(s),
                        sum(gap > 1),
                        sum(gap > 1.5),
                        max(gap),
                        max(abs(h - s) / u),
                        max(abs(h - q) / u),
                    ]
                )


if __name__ == "__main__":
    audit()
