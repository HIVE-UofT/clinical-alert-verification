"""Check the worked example against the PMML thresholds and both stored leaf indices."""

from pathlib import Path
from io import BytesIO
import xml.etree.ElementTree as ET
from zipfile import ZipFile
import json
from collections import Counter
import numpy as np
import pandas as pd


def main():
    root = Path(__file__).resolve().parent.parent
    stem = "Diabetes_2028_std"
    key = stem + "_Tree"
    with (
        ZipFile(root / "models.zip") as models,
        ZipFile(root / "numbers.zip") as numbers,
    ):
        model = ET.fromstring(models.read(key + ".pmml"))
        with np.load(BytesIO(numbers.read("next/" + key + ".npz"))) as tree:
            a = dict(tree)
        with np.load(BytesIO(numbers.read("next/" + stem + ".npz"))) as test:
            x = test["X"]
    with ZipFile(root / "single_trees" / "predictions.zip") as pred:
        with np.load(BytesIO(pred.read("next/" + key + ".npz"))) as scored:
            np.testing.assert_array_equal(scored["d10"], a["PMML"])
    v = x.astype("float32").astype(float)
    w = np.array(
        json.loads(
            pd.DataFrame(x).to_json(orient="split", index=False, double_precision=10)
        )["data"]
    )
    left, right, feature, s = [
        a[name] for name in ("left", "right", "feature", "threshold")
    ]
    exported = np.zeros_like(s)
    predicates = model.findall(".//{*}SimplePredicate")
    assert all(i.get("operator") == "lessOrEqual" for i in predicates)
    assert [i.get("field") for i in predicates] == [
        "x" + str(i) for i in feature[left >= 0]
    ]
    exported[left >= 0] = [float(i.get("value")) for i in predicates]
    lost = np.flatnonzero((a["native"] > 0.50) & (a["PMML"] <= 0.50))
    branches = Counter()
    for i in lost:
        node = 0
        while left[node] >= 0:
            j = feature[node]
            first = v[i, j] <= s[node]
            second = w[i, j] <= exported[node]
            if first != second:
                branches[j, v[i, j], s[node], w[i, j], exported[node]] += 1
                break
            node = left[node] if first else right[node]
        assert left[node] >= 0
        for inputs, threshold, leaf in ((v, s, "leaf"), (w, exported, "pmleaf")):
            k = node
            while left[k] >= 0:
                k = left[k] if inputs[i, feature[k]] <= threshold[k] else right[k]
            assert k == a[leaf][i]
    print(len(lost), "removed alerts at 0.50 in the first diabetes test set.")
    print(
        "First branch to change: feature, original input, split, JSON value, PMML split, count"
    )
    for row, count in branches.most_common():
        print(*row, count)


if __name__ == "__main__":
    main()
