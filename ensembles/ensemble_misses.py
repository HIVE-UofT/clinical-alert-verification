"""Inspect exceptions to the target with 50 records, after evaluation."""

from pathlib import Path
import numpy as np
import pandas as pd
from ensemble_select import plans

root = Path(__file__).resolve().parent
out = root / "results"
misses = pd.read_csv(out / "below_target.csv")
records = []
for r in misses[misses.B == 50].itertuples():
    name = f"{r.data}_{r.seed}_{r.model}.npz"
    with np.load(root / "cache" / "fitted" / name) as pair:
        p, q = pair["native"], pair[r.wire]
    with np.load(root / "cache" / "trace" / name) as archive:
        trace = dict(archive)
    z = (p > r.t) != (q > r.t)
    assert z.sum() == r.D
    rank, pool = plans(trace, r.t, r.wire)["aggregate"]
    assert not len(pool)
    for i in np.flatnonzero(z):
        order = np.flatnonzero(rank == i)
        records.append(
            dict(
                data=r.data,
                seed=r.seed,
                model=r.model,
                wire=r.wire,
                cutoff=r.t,
                native=p[i],
                exported=q[i],
                input_replay=trace["sim_" + r.wire][i],
                flagged_count=trace["near_" + r.wire].sum(),
                priority_position=1 + int(order[0]) if len(order) else None,
                test_size=len(p),
                probability_50=r.aggregate,
            )
        )
pd.DataFrame(records).to_csv(out / "misses_50.csv", index=False)
