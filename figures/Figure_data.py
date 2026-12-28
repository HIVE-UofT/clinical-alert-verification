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


def missed_case(root):
    import sys
    sys.path.insert(0,str(root.resolve()))
    from ensemble_select import plans
    key = 'Support_2029_HB.npz'
    with np.load(root/'cache'/'trace'/key) as ar:
        tr = dict(ar)
    with np.load(root/'cache'/'fitted'/key) as ar:
        p, q = ar['native'], ar['binary32']
    order, pool = plans(tr,.5,'binary32')['aggregate']
    assert not len(pool) and len(order)==2361
    assert ((p>.50)!=(q>.50)).sum()==1
    assert p[order[235]]<.50<q[order[235]]
    out=pd.DataFrame({'priority':np.arange(1,301),'p':p[order[:300]],'q':q[order[:300]]})
    out.to_csv(HOME/'ranked_scores.csv',index=False)


def tables(root):
    d=pd.read_csv(root/'results/detection_all.csv.gz')
    use=d.loc[(d.t=='0.5')&(d.data=='All')&(d.model=='All')&(d.inclusive==0)&
              d.rule.isin(['aggregate','aware','distance','hybrid','random','scaled'])]
    cols=['wire','rule','B','affected','reached','totalD','expected_found']
    use.loc[(use.wire=='All')|(use.B==5),cols].to_csv(HOME/'sampling.csv',index=False)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',type=Path,default=HOME.parent/'ensembles')
    src=parser.parse_args().root
    score_pairs(src)
    missed_case(src)
    tables(src)
