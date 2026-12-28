"""Check released inputs and reproduce pooled detection counts from fit-level results."""
from pathlib import Path
from hashlib import sha256
import sys
import subprocess

import numpy as np
import pandas as pd

root = Path(__file__).resolve().parent
if not __debug__:
    raise RuntimeError("Enable assertions.")
for line in (root / "artifacts.sha256").read_text().splitlines():
    digest, name = line.split(maxsplit=1)
    assert sha256((root / name).read_bytes()).hexdigest() == digest, name
for folder in ("extension", "replay"):
    base = root / folder / "results"
    rows = pd.read_csv(base / "comparisons.csv.gz")
    pooled = pd.read_csv(base / "summary.csv").query("model=='All'")
    if folder == "extension":
        pooled = pooled.query("data=='All'")
    for r in pooled.itertuples():
        fit = rows[rows.t == r.t]
        if folder == "replay":
            is_tree = fit.model.isin(["Tree", "Leaf20"])
            ref = ["binary32", "d10"]
            stress = ["d4", "d6", "d8", "d12", "d15", "half"]
            wires = {"ref": ref, "stress": stress, "old": ref + stress}.get(r.wire, [r.wire])
            fit = fit[fit.wire.isin(wires) & (is_tree == (r.group == "CART"))]
        assert len(fit) == r.n and fit.D.sum() == r.D and (fit.D > 0).sum() == r.affected
        for rule in ["source", "closest", "split", "joint", "joint_all"]:
            for budget in [5, 50]:
                name = f"{rule}_{budget}"
                assert (fit[name+"_P"] >= 0.95).sum() == getattr(r, name+"_P"), (folder,name,r.t)
                np.testing.assert_allclose(fit[name+"_E"].sum(), getattr(r, name+"_E"), atol=1e-9)
    print(folder, len(pooled), "pooled rows checked", flush=True)
for name in ["extension/check.py", "figures/check_figures.py"]:
    subprocess.run([sys.executable, "-B", root / name], check=True)
