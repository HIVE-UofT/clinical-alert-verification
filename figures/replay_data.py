"""Tables for Figure 2. Regenerate after timing and comparison summaries."""

from pathlib import Path
import pandas as pd

base = Path(__file__).resolve().parent
root = base.parent / "replay/results"
s = pd.read_csv(root / "summary.csv")
choose = ["d10", "binary32", "stress", "jp10", "tl64", "tl32", "tl16"]
s = (
    s[(s.model == "All") & (s.group == "ensemble") & (s.t == 0.5)]
    .set_index("wire")
    .loc[choose]
)
h = pd.read_csv(base.parent / "hummingbird/results/summary.csv")
h = h[(h.data == "All") & (h.model == "All") & (h.t == 0.5)]
assert len(h) == 1
s = pd.concat([s, h.assign(wire="hummingbird").set_index("wire")], join="inner")
cols = ["affected", "D", "source_5_P", "closest_5_P", "split_5_P", "joint_5_P"]
for rule in ("joint", "joint_all", "closest"):
    for b in (5, 50):
        name = f"{rule}_{b}"
        s[name] = 100 * s[name + "_E"] / s.D
        cols.append(name)
s[cols].to_csv(base / "replay_summary.csv")
f = pd.read_csv(root / "timing_fits.csv")
f = f[(f.B == 5) & (f["mode"] == "joint")]
assert len(f) == 60
f[
    [
        "data",
        "model",
        "seed",
        "N",
        "batch_ms",
        "all_batch_ms",
        "serial_ms",
        "all_serial_ms",
    ]
].to_csv(base / "runtime.csv", index=False)
