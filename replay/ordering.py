"""Sensitivity to record order and ties at cutoff .50 and budget five.

Each of 1,000 trials uses two independent random permutations per partition.
One sets the test order for all reservations and the other breaks equal
score distances. All methods, models and settings within the same test
partition share both permutations. The first run uses the published order.
"""
from io import BytesIO
from zipfile import ZipFile
import numpy as np
import pandas as pd
from evidence import BASE, WIRES, T

SEED = 20261227
DRAWS = 1000
RULES = {'source':4, 'joint':4, 'closest':5}


def eligible(pool, distance, k):
    """Keep all records tied at the last eligible distance."""
    if len(pool) <= k:
        return pool
    d = distance[pool]
    return pool[d <= np.partition(d, k-1)[k-1]]


def nearest(pool, distance, ties, k):
    a = ties[:, pool]
    ranks = np.lexsort((a, np.broadcast_to(distance[pool], a.shape)), axis=1)
    return pool[ranks[:, :k]]


def select(signals, near, order):
    """Reserve the first unused record per signal, then fill from the near list."""
    rows = len(order)
    selection = np.full((rows, 4), -1, dtype=int)
    count = np.zeros(rows, dtype=int)
    for signal in signals:
        ix = np.flatnonzero(signal)
        if not len(ix):
            continue
        a = order[:, ix]
        for j in range(3):
            a[selection[:, j, None] == ix] = np.inf
        pos = a.argmin(axis=1)
        ok = np.isfinite(a[np.arange(rows), pos])
        selection[ok, count[ok]] = ix[pos[ok]]
        count[ok] += 1
    # At most one additional eligible record is consumed per reservation.
    # The first four near records therefore suffice to fill four positions.
    for col in near.T:
        ok = (count < 4) & np.all(selection != col[:, None], axis=1)
        selection[ok, count[ok]] = col[ok]
        count[ok] += 1
    assert (count == 4).all()
    return selection


def run():
    out = BASE / 'results'
    frame = pd.read_csv(out / 'comparisons.csv.gz')
    a = frame[(frame.t == .50) & (frame.D > 0) & frame.wire.isin(WIRES) &
              frame.model.isin(['RF', 'GB', 'HB'])].reset_index(drop=True)
    assert len(a) == 787 and a.D.sum() == 8043
    rng = np.random.default_rng(SEED)
    hits = {k:np.zeros((len(a), DRAWS + 1), np.uint8) for k in RULES}
    with ZipFile(BASE / 'decisions.zip') as pack:
        for (data, seed), group in a.groupby(['data', 'seed']):
            n = int(group.N.iloc[0])
            # Continuous priorities induce uniform random permutations.
            order = rng.random((DRAWS + 1, n))
            ties = rng.random((DRAWS + 1, n))
            order[0] = np.arange(n)
            ties[0] = np.random.default_rng(2027).permutation(n)
            for model, sub in group.groupby('model'):
                with np.load(BytesIO(pack.read(f'{data}_{seed}_{model}.npz'))) as f:
                    p, masks = f['p'], f['masks']
                assert len(p) == n
                distance = abs(p - .50)
                closest = nearest(eligible(np.arange(n), distance, 5), distance, ties, 5)
                rounding = (p.astype('f').astype(float) > .50) != (p > .50)
                for row in sub.itertuples():
                    bits = masks[WIRES.index(row.wire), T.index(.50)]
                    near, sim, _, joint, _, accum, changed = np.unpackbits(
                        bits, axis=-1, count=n).astype(bool)
                    pool = eligible(np.flatnonzero(near), distance, 4)
                    near_order = nearest(pool, distance, ties, 4)
                    extra = [rounding, accum] if row.wire in ('half', 'binary32') else []
                    picks = {'closest':closest,
                             'joint':select([joint] + extra, near_order, order),
                             'source':select([sim] + extra, near_order, order)}
                    assert changed.sum() == row.D
                    for rule, ix in picks.items():
                        h = changed[ix].sum(axis=1)
                        assert h[0] == getattr(row, rule + '_5_h')
                        hits[rule][row.Index] = h
    ref = a.wire.isin(['d10','binary32'])
    values = {'trial':np.arange(DRAWS + 1)}
    rows = []
    for rule, c in RULES.items():
        for label, group in [('all', a), ('reference', a[ref]), ('stress', a[~ref])]:
            h = hits[rule][group.index]
            D, N = group.D.to_numpy()[:,None], group.N.to_numpy()[:,None]
            # For the two replay selectors only one random draw remains.
            # Integrate this draw exactly, as in the primary analysis.
            residual = (5-c) * (D-h) / (N-c)
            detected = ((h > 0) | (residual >= .95)).sum(axis=0)
            recovery = 100 * (h + residual).sum(axis=0) / D.sum()
            assert detected[0] == (group[rule + '_5_P'] >= .95).sum()
            np.testing.assert_allclose(recovery[0],100*group[rule + '_5_E'].sum()/D.sum())
            for metric, x in [('detected',detected),('recovery_percent',recovery)]:
                values['_'.join([rule,label,metric])] = x
                rows.append([rule,label,len(group),metric,x[0],x[1:].min(),
                             np.median(x[1:]),x[1:].max()])
    summary = pd.DataFrame(rows, columns='rule scope affected metric fixed minimum median maximum'.split())
    pd.DataFrame(values).to_csv(out/'order_trials.csv', index=False)
    summary.to_csv(out/'order_summary.csv', index=False)
    print(summary.round(4).to_string(index=False))


if __name__ == '__main__':
    if not __debug__:
        raise RuntimeError('Enable Python assertions.')
    run()
