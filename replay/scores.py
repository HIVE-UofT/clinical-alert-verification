"""Lossless per-record ensemble probabilities, in the original held-out row order.

Run python replay/scores.py to verify the archive, or add --extract DIR for
one NPZ per fit. The array "native" is p. Each other key names a q vector
as in comparisons.csv.gz. For example, with ZipFile('scores.zip') as z,
read_scores(z, 'Breast_2028_GB')['jp10'] returns the JPMML JSON scores.
Only packing requires the caches from the original scoring runs.
"""
import argparse
import csv
from hashlib import sha256
from io import BytesIO, StringIO
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED

import numpy as np
from evidence import BASE, WIRES, NEW, T, FIELDS

# Original NPZ field order, for checking the reference compressed file hashes.
BASE_SIGNALS = 'native binary32 half d10 d4 d6 d8 d12 d15'.split()
SOURCE = {'jpmml': {'jp10': 'd10', 'jpdirect': 'direct'},
          'treelite': {'tl64': 'binary64', 'tl32': 'binary32', 'tl16': 'half'}}
# Coding predictors only. Every vector can be reconstructed bit for bit.
REF = {'half': 'binary32', 'jp10': 'd10', 'jpdirect': 'jp10',
       'tl64': 'native', 'tl32': 'tl64', 'tl16': 'tl32', 'd10': 'native'}


def predictor(scores, key):
    if key == 'binary32':
        return scores['native'].astype('<f4').astype('<f8')
    return scores[REF.get(key, 'd10')]


def encode(scores):
    # XOR the bytes, then group each byte position to improve ZIP compression.
    rows = []
    for key in BASE_SIGNALS + NEW:
        a = scores[key].view('<u8')
        if key != 'native':
            a = a ^ predictor(scores, key).view('<u8')
        rows.append(a.view('u1').reshape(-1, 8).T)
    return np.stack(rows).tobytes()


def read_scores(archive, key):
    """Read one ensemble fit from an open ZipFile. No features or labels needed."""
    block = np.frombuffer(archive.read(key + '.bin'), dtype='u1')
    rows = block.reshape(len(BASE_SIGNALS + NEW), 8, -1)
    scores = {}
    for name, row in zip(BASE_SIGNALS + NEW, rows, strict=True):
        bits = row.T.copy().view('<u8').ravel()
        if name != 'native':
            bits ^= predictor(scores, name).view('<u8')
        scores[name] = bits.view('<f8')
    return scores


def manifest(stream):
    rows = list(csv.DictReader(stream))
    table = {r['key']: r for r in rows}
    assert len(rows) == len(table) == 360
    return table


def digest(a):
    return sha256(a.tobytes()).hexdigest()


def pack(args, fits):
    hashes = StringIO()
    table = csv.DictWriter(hashes, fieldnames=['key'] + BASE_SIGNALS + NEW)
    table.writeheader()
    with ZipFile(args.archive, 'w', ZIP_DEFLATED, compresslevel=5) as out:
        for key, fit in fits.items():
            body = (args.root / 'cache/fitted' / (key + '.npz')).read_bytes()
            assert sha256(body).hexdigest() == fit['paired_sha256'], key
            with np.load(BytesIO(body)) as z:
                scores = {k: z[k] for k in BASE_SIGNALS}
            for folder, names in SOURCE.items():
                with np.load(args.cache / folder / (key + '.npz')) as z:
                    scores.update({k: z[v] for k, v in names.items()})
            assert all(a.dtype == '<f8' and a.shape == (int(fit['N']),) for a in scores.values())
            table.writerow(dict(key=key, **{k: digest(a) for k, a in scores.items()}))
            out.writestr(key + '.bin', encode(scores))
        out.writestr('sha256.csv', hashes.getvalue())


def verify(args, fits):
    if args.extract:
        args.extract.mkdir(parents=True, exist_ok=True)
    source = {}
    for folder in SOURCE:
        with (args.results / (folder + '_manifest.csv')).open() as f:
            source[folder] = manifest(f)
    rows = matched = 0
    with ZipFile(args.archive) as z, ZipFile(args.decisions) as decisions:
        hashes = manifest(StringIO(z.read('sha256.csv').decode()))
        assert len(z.namelist()) == 361
        for key, fit in fits.items():
            scores = read_scores(z, key)
            p = scores['native']
            assert len(p) == int(fit['N']) and digest(p) == fit['native']
            rows += len(p)
            for k, a in scores.items():
                assert digest(a) == hashes[key][k] and np.isfinite(a).all(), (key, k)
            for folder, names in SOURCE.items():
                for k, name in names.items():
                    assert hashes[key][k] == source[folder][key][name + '_sha256'], (key, k)
            # The raw hashes above are portable. Compressed bytes also depend on zlib and NumPy.
            body = BytesIO()
            np.savez_compressed(body, **{k: scores[k] for k in BASE_SIGNALS})
            matched += int(sha256(body.getvalue()).hexdigest() == fit['paired_sha256'])
            with np.load(BytesIO(decisions.read(key + '.npz'))) as a:
                np.testing.assert_array_equal(p, a['p'])
                masks = a['masks'][:, :, FIELDS.index('q')]
            for i, name in enumerate(WIRES + NEW):
                for j, t in enumerate(T):
                    actual = np.packbits((p > t) != (scores[name] > t))
                    np.testing.assert_array_equal(actual, masks[i, j], err_msg=f'{key} {name} {t}')
            if args.extract:
                np.savez(args.extract / (key + '.npz'), **scores)
    assert rows == 2934000
    print(f'Verified {len(fits)} fits, {rows:,} native and {rows * (len(BASE_SIGNALS + NEW)-1):,} '
          f'target scores, and {len(fits) * len(WIRES + NEW) * len(T):,} strict decision masks.')
    print(f'Reference compressed NPZ hashes reproduced {matched}/360 (NumPy and zlib dependent).')


if __name__ == '__main__':
    if not __debug__:
        raise RuntimeError('Enable Python assertions.')
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--archive', type=Path, default=BASE/'scores.zip')
    parser.add_argument('--decisions', type=Path, default=BASE/'decisions.zip')
    parser.add_argument('--root', type=Path, default=BASE.parent/'ensembles')
    parser.add_argument('--results', type=Path, default=BASE/'results')
    parser.add_argument('--extract', type=Path)
    parser.add_argument('--pack', action='store_true', help='Rebuild the score archive before verification')
    parser.add_argument('--cache', type=Path, default=BASE/'cache')
    args = parser.parse_args()
    with (args.root/'results/fit_hashes.csv').open() as f:
        fits = manifest(f)
    if args.pack:
        pack(args, fits)
    verify(args, fits)
