"""Synthetic branch checks at and around nine exactly representable splits.

Run python single_trees/probes.py from the staged analysis directory. This isolates the input
writer. The PMML threshold is a decimal that recovers the source split exactly.
These tests use no clinical records and do not estimate clinical frequencies.
"""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
import xml.etree.ElementTree as ET

import numpy as np
import pandas as pd
from pypmml import Model
from pypmml.base import PMMLContext
from sklearn.tree import DecisionTreeClassifier

from policy import trace, transport


BASE = Path(__file__).resolve().parent
PLACES = (4, 6, 8, 10, 12, 15)
SPLITS = (0.0, *(sign * 2.0**k for k in (-40, -20, -10, 0) for sign in (-1, 1)))


def inputs(s):
    tests = {"equal": s}
    for sign, label in ((-1, "below"), (1, "above")):
        for dt in (np.float32, np.float64):
            tests[f"{label}_adjacent_{dt.__name__}"] = float(
                np.nextafter(dt(s), dt(sign * np.inf))
            )
        for k in (*PLACES, 16):
            tests[f"{label}_1e-{k}"] = s + sign * 10.0 ** (-k)
    # Deduplicate when adding an offset rounds to an existing binary64 value.
    unique = {}
    for name, value in tests.items():
        unique.setdefault(value, name)
    return list(unique.values()), np.array(list(unique)).reshape(-1, 1)


def build(s, x, dest):
    d = max(abs(s) / 2, 2.0**-20) if s else 1.0
    model = DecisionTreeClassifier(random_state=1).fit([[s - d], [s + d]], [0, 1])
    tree = model.tree_
    assert tree.node_count == 3 and tree.threshold[0] == s
    arrays = dict(
        left=tree.children_left,
        right=tree.children_right,
        feature=tree.feature,
        threshold=tree.threshold,
        positive=tree.value[:, 0, 1],
        native=model.predict_proba(x)[:, 1],
    )
    # This is the same two-leaf PMML test fixture as the earlier type controls.
    fixture = BASE / "probe_template.pmml"
    ET.register_namespace("", "http://www.dmg.org/PMML-4_4")
    xml = ET.parse(fixture)
    node = xml.find(".//{*}SimplePredicate")
    assert node.get("operator") == "lessOrEqual" and node.get("field") == "x3"
    node.set("value", repr(s))
    xml.write(dest, encoding="utf-8", xml_declaration=True)
    return model, arrays, Model.load(str(dest))


def run(s, file):
    keys, x = inputs(s)
    stump, a, pm = build(s, x, file)
    for places in PLACES:
        wire = "d" + str(places)
        payload = pd.DataFrame(x, columns=["x3"]).to_json(
            orient="split", index=False, double_precision=places
        )
        y = np.array(json.loads(payload)["data"], dtype=float)
        assert np.array_equal(y, transport(x, wire))
        near, _, scaled, sim = trace(x, a, y)
        old = scaled <= 1.0
        reference = a["native"]
        native_replay = stump.predict_proba(y)[:, 1]
        msg = json.loads(pm.call("predict", payload))
        observed = np.array(msg["data"], dtype=float)[
            :, msg["columns"].index("probability(1)")
        ]
        assert np.array_equal(observed, sim), (s, places, keys, observed, sim)
        flips = reference != observed
        assert not (flips & ~near).any()
        for i, name in enumerate(keys):
            yield dict(
                split=s,
                places=places,
                probe=name,
                x=x[i, 0],
                x32=float(np.float32(x[i, 0])),
                wire_value=y[i, 0],
                native=reference[i],
                native_after_json=native_replay[i],
                simulated=sim[i],
                PyPMML=observed[i],
                changed=int(flips[i]),
                old_flag=int(old[i]),
                new_flag=int(near[i]),
                old_miss=int(flips[i] and not old[i]),
                new_miss=int(flips[i] and not near[i]),
            )


if __name__ == "__main__":
    PMMLContext.getOrCreate(java_opts=["-Xmx350m", "-XX:ActiveProcessorCount=1"])
    with TemporaryDirectory() as tmp:
        records = pd.DataFrame(
            [r for s in SPLITS for r in run(s, Path(tmp) / f"{s}.pmml")]
        )
    assert not records.duplicated(["split", "places", "x"]).any()
    z = records.query("split == 0 and places == 10 and x == 1e-12").iloc[0]
    assert z.native == 1 and z.native_after_json == z.PyPMML == 0
    assert z.old_miss == 1 and z.new_flag == 1
    cols = ["changed", "old_flag", "new_flag", "old_miss", "new_miss"]
    print(len(records), "conditions")
    print(records.groupby("places")[cols].sum())
    print(records.groupby("split")[cols].sum())
    print(records[cols].sum())
    folder = BASE / "results"
    folder.mkdir(exist_ok=True)
    records.to_csv(folder / "probes.csv", index=False)
