"""Calculate ranks for the diabetes example and count forest ties at 0.20."""
import io
from zipfile import ZipFile
import numpy as np
from evidence import BASE, FIELDS, WIRES, T
from scores import read_scores
from ranking import rank

key = "Diabetes_2028_RF"
with ZipFile(BASE / "scores.zip") as scores, ZipFile(BASE / "decisions.zip") as decisions:
    fit = read_scores(scores, key)
    p, q = fit["native"], fit["d10"]
    changed = np.flatnonzero((p > .5) != (q > .5))
    i = changed[np.argmax(abs(p[changed] - q[changed]))]
    with np.load(io.BytesIO(decisions.read(key + ".npz"))) as data:
        masks = data["masks"][WIRES.index("d10"), T.index(.5)]
    near, _, _, joint, _, total, _ = np.unpackbits(masks, axis=1, count=len(p)).astype(bool)
    tr = dict(native=p, near_d10=near, joint_d10=(p > .5) ^ joint,
              sum32_d10=(p > .5) ^ total)
    for rule in ("closest", "joint"):
        order = rank(tr, .5, "d10", rule)
        print(key, rule, "rank", int(np.flatnonzero(order == i)[0]) + 1)

    ties = []
    for name in scores.namelist():
        if name.endswith("_RF.bin"):
            fit = read_scores(scores, name[:-4])
            p, q = fit["native"], fit["binary32"]
            ties.extend(q[(p == .2) & (q > .2)])
    print("Forest scores at 0.20 crossing the cutoff:", len(ties))
    print("Rounded cutoff:", float(np.float32(.2)), "ONNX values:", np.unique(ties).tolist())
