"""Aggregate matched scores for the figures after the ensemble analysis."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd

HOME = Path(__file__).resolve().parent
MODELS = ["RF", "GB", "HB"]


def score_pairs(root):
    density, switches = [], []
    for model, bins in zip(MODELS, (200, 50, 100)):
        files = sorted((root / "cache" / "fitted").glob(f"*_{model}.npz"))
        assert len(files) == 120
        grid = np.zeros((bins, bins), dtype=int)
        events, n = [], 0
        for file in files:
            with np.load(file) as scores:
                p, q = scores["native"], scores["d10"]
            n += len(p)
            z = (p > 0.5) != (q > 0.5)
            grid += np.histogram2d(p[~z], q[~z], bins=bins,
                                   range=((0, 1), (0, 1)))[0].astype(int)
            events.extend(zip(p[z], q[z]))
        assert n == 978000 and grid.sum() + len(events) == n
        for i, j in zip(*np.nonzero(grid)):
            density.append((model, i/bins, j/bins, 1/bins, grid[i,j]))
        switches.extend((model,a,b) for a,b in sorted(events))
    pd.DataFrame(density,columns=['model','p0','q0','width','count']).to_csv(HOME/'agreement.csv',index=False)
    pd.DataFrame(switches,columns=['model','p','q']).to_csv(HOME/'switched.csv',index=False)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',type=Path,default=HOME.parent/'ensembles')
    src=parser.parse_args().root
    score_pairs(src)
