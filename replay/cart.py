"""Four numerical conditions on the 240 archived single trees.

All paths use source leaf probabilities. Only the two values compared at each
split are varied. The observed PMML/ONNX probabilities are kept separate from
these counterfactuals. Run after ensembles/prep.py.
"""
import argparse
from hashlib import sha256
from io import BytesIO
from pathlib import Path
import sys
import xml.etree.ElementTree as ET
from zipfile import ZipFile

import numpy as np
import onnx
import pandas as pd

BASE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE / 'ensembles'))
from ensemble_cart import CUTS, WIRES, trace, transport
from ensemble_select import plans


def pmml_cuts(xml_bytes, a):
    """Validate topology as well as branch features in a flattened PMML tree."""
    root = ET.fromstring(xml_bytes).find('./{*}TreeModel/{*}Node')
    assert root is not None and root.find('./{*}True') is not None
    cuts = np.full(len(a['left']), np.nan)

    def align(xml, j):
        children = xml.findall('./{*}Node')
        if not children:
            # A terminal score corresponds to a terminal source node.
            assert a['left'][j] == -1 and 'score' in xml.attrib
            return
        # PMML emits the left branch condition and flattens a right subtree
        # into its ordered siblings. The final unconditional branch is a leaf.
        for child in children[:-1]:
            assert a['left'][j] >= 0 and not np.isfinite(cuts[j])
            pred = child.find('./{*}SimplePredicate')
            assert pred is not None and pred.get('operator') == 'lessOrEqual'
            assert pred.get('field') == 'x' + str(a['feature'][j])
            cuts[j] = float(pred.get('value'))
            align(child, a['left'][j])
            j = a['right'][j]
        assert children[-1].find('./{*}True') is not None
        align(children[-1], j)

    align(root, 0)
    assert np.array_equal(np.isfinite(cuts), a['left'] >= 0)
    return cuts


def onnx_cuts(proto_bytes, a):
    (node,) = [n for n in onnx.load_model_from_string(proto_bytes).graph.node
               if n.op_type == 'TreeEnsembleClassifier']
    attr = {q.name:q for q in node.attribute}
    inside = a['left'] >= 0
    assert set(attr['nodes_treeids'].ints) == {0}
    np.testing.assert_array_equal(attr['nodes_nodeids'].ints,np.arange(len(inside)))
    np.testing.assert_array_equal(attr['nodes_modes'].strings,
                                  np.where(inside,b'BRANCH_LEQ',b'LEAF'))
    for on, src in [('featureids','feature'),('truenodeids','left'),('falsenodeids','right')]:
        np.testing.assert_array_equal(np.asarray(attr['nodes_'+on].ints)[inside], a[src][inside])
    cuts = np.asarray(attr['nodes_values'].floats, dtype=float)
    assert np.isfinite(cuts[inside]).all()
    return cuts


def traverse(a, X, cuts):
    left, right, feature = [a[k] for k in ('left','right','feature')]
    leaf = np.zeros(len(X),int)
    active = np.arange(len(X))
    while len(active):
        active = active[left[leaf[active]]>=0]
        j = leaf[active]
        leaf[active] = np.where(X[active,feature[j]] <= cuts[j], left[j], right[j])
    return leaf


def read_archive(z, name):
    with np.load(BytesIO(z.read(name)),allow_pickle=False) as f:
        return dict(f)


def make(root, repo, out):
    out.mkdir(parents=True,exist_ok=True)
    hashes = pd.read_csv(root/'reference_hashes.csv').set_index(['data','seed'])
    cols = ['data','seed','model','wire','t']
    counts = []
    with (ZipFile(repo/'models.zip') as models, ZipFile(repo/'numbers.zip') as source,
          ZipFile(repo/'single_trees/predictions.zip') as scores):
        keys = sorted({n.rsplit('_',1)[0] for n in scores.namelist()})
        assert len(keys)==120
        for i, group in enumerate(keys,1):
            data, seed, mode = Path(group).name.split('_')
            assert mode == 'std'
            with np.load(root/'cache'/f'{data}_{seed}.npz',allow_pickle=False) as d:
                x = d['X']
            assert sha256(x.tobytes()).hexdigest() == hashes.loc[(data,int(seed)),'matrix']
            v = x.astype('f').astype(float)
            sent = {w:transport(x,w) for w in WIRES}
            for model in ('Tree','Leaf20'):
                name = f'{group}_{model}.npz'
                stem = Path(name).stem
                a = read_archive(source, name)
                q = read_archive(scores, name)
                native = traverse(a,v,a['threshold'])
                np.testing.assert_array_equal(native,a['leaf'])
                np.testing.assert_array_equal(a['positive'][native],a['native'])
                cuts = {'pmml':pmml_cuts(models.read(stem+'.pmml'),a),
                        'onnx':onnx_cuts(models.read(stem+'.onnx'),a)}
                split = {k:a['positive'][traverse(a,v,s)] for k,s in cuts.items()}
                rec = {}
                for wire,y in sent.items():
                    engine = 'pmml' if wire.startswith('d') else 'onnx'
                    rec.update(trace(x,a,y,wire))
                    rec['split_'+wire] = split[engine]
                    joint_leaf = traverse(a,y,cuts[engine])
                    if wire=='d10':
                        np.testing.assert_array_equal(joint_leaf,a['pmleaf'])
                    rec['joint_'+wire] = a['positive'][joint_leaf]
                    target = q['onnx' if wire=='binary32' else wire]
                    if wire in ('d10','binary32'):
                        np.testing.assert_array_equal(target,a[engine.upper()])
                    rec['q_'+wire] = target
                    for t in CUTS:
                        before = a['native']>t
                        changed = before!=(target>t)
                        row = [data,int(seed),model,wire,t,len(x),int(changed.sum())]
                        for scenario in ('sim','split','joint'):
                            cand = before!=(rec[scenario+'_'+wire]>t)
                            row.extend([int(cand.sum()),int((changed & cand).sum())])
                        choices = plans(rec,t,wire)['aggregate'][0][:4]
                        row.extend([len(choices),int(changed[choices].sum())])
                        counts.append(row)
                np.savez_compressed(out/f'{data}_{seed}_{model}.npz',**rec)
            if i%15==0:
                print('Single trees:',2*i,flush=True)
    df = pd.DataFrame(counts,columns=cols+'N D input input_tp split split_tp joint joint_tp c h'.split())
    assert len(df)==5760
    original = pd.read_csv(root/'results/cart_checks.csv')
    old = original.query("rule=='aggregate' and B==5 and inclusive==0")
    names = ['N','D','c','h']
    pd.testing.assert_frame_equal(df.query('D>0').set_index(cols)[names].sort_index(),
                                  old.set_index(cols)[names].sort_index())
    print('Single-tree selection counts match for all affected comparisons.')
    df.to_csv(out/'cart_validation.csv',index=False)
    print(df.groupby(['wire','t'])[['D','input','input_tp','split','split_tp','joint','joint_tp']].sum().to_string())


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',type=Path,default=BASE/'ensembles')
    parser.add_argument('--repo',type=Path,default=BASE)
    parser.add_argument('--out',type=Path,default=BASE/'replay/cache/cart')
    args = parser.parse_args()
    if not __debug__:
        raise RuntimeError('Enable Python assertions.')
    make(args.root,args.repo,args.out)
