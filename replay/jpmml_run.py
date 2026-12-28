"""Read each ensemble PMML file using the JPMML evaluator in its own JVM.

Only the prepared numeric records and PMML file are used for scoring.
d10 reproduces pandas JSON transmission, decoded to Python numbers.
direct uses the same standardized records at full binary64 precision.
The reader applies the feature types declared by the PMML file in both cases.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from importlib.metadata import version
from pathlib import Path
import json
import os

for name in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS'):
    os.environ[name]='1'
import numpy as np
import pandas as pd
import jpype
from jpmml_evaluator import make_evaluator, _classpath
from jpmml_evaluator.jpype import JPypeBackend

BASE=Path(__file__).resolve().parent.parent


def start():
    JPypeBackend.createJVM(jvm_options=['-Xmx530m','-XX:-UsePerfData','-XX:ActiveProcessorCount=1','-XX:+UseSerialGC'])


def evaluate(frame,evaluator):
    # Bound the per-call memory used for intermediate segment results.
    return np.concatenate([batch(frame.iloc[i:i+1024],evaluator)
                           for i in range(0,len(frame),1024)])


def batch(frame,evaluator):
    result=evaluator.evaluateAll(frame,parallelism=1)
    assert len(result)==len(frame) and result.index.equals(frame.index)
    if 'errors' in result and result['errors'].notna().any():
        raise RuntimeError(str(result['errors'].dropna().iloc[0]))
    p=result[['probability(0)','probability(1)']].to_numpy(dtype=float)
    assert np.isfinite(p).all() and p.min()>=-1e-6 and p.max()<=1+1e-6
    np.testing.assert_allclose(p.sum(axis=1),1.,rtol=0,atol=1e-5)
    return p[:,1].copy()


def run(task):
    root,out,data,seed,kind,expected_hash=task
    key=f'{data}_{seed}_{kind}'
    path=root/'cache'/'fitted'/(key+'.pmml')
    target=out/(key+'.npz')
    with np.load(root/'cache'/f'{data}_{seed}.npz',allow_pickle=False) as a:
        x=a['X']
    assert x.dtype==np.float64 and np.isfinite(x).all() and sha256(x.tobytes()).hexdigest()==expected_hash
    cols=[f'x{i}' for i in range(x.shape[1])]
    frame=pd.DataFrame(x,columns=cols)
    json10=np.concatenate([np.asarray(json.loads(frame.iloc[i:i+2000].to_json(
        orient='split',index=False,double_precision=10))['data'],dtype=float)
        for i in range(0,len(x),2000)])
    assert json10.shape==x.shape and np.isfinite(json10).all()
    e=make_evaluator(path.absolute(),backend='jpype',transpile=False).verify()
    try:
        fields={f.name:f.dataType for f in e.getInputFields()}
        assert fields and set(fields)<=set(cols)
        assert set(fields.values())<={'float','double'}
        assert [f.name for f in e.getTargetFields()]==['label']
        d10=evaluate(pd.DataFrame(json10,columns=cols),e)
        direct=evaluate(frame,e)
    finally:
        e.close()
    np.savez_compressed(target,d10=d10,direct=direct)
    print(key,len(x),flush=True)
    return dict(key=key,N=len(x),types=','.join(sorted(set(fields.values()))),
                model_sha256=sha256(path.read_bytes()).hexdigest(),
                input_sha256=expected_hash,d10_input_sha256=sha256(json10.tobytes()).hexdigest(),
                d10_sha256=sha256(d10.tobytes()).hexdigest(),direct_sha256=sha256(direct.tobytes()).hexdigest(),
                java=str(jpype.JClass('java.lang.System').getProperty('java.version')),
                jpype=version('jpype1'),interface=version('jpmml-evaluator'),
                evaluator=next(Path(a).name for a in _classpath([])
                               if Path(a).name.startswith('pmml-evaluator-1.')))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,default=BASE/'ensembles')
    p.add_argument('--out',type=Path,default=BASE/'replay/cache/jpmml')
    p.add_argument('--workers',type=int,choices=range(1,9),default=2)
    args=p.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    assert version('jpmml-evaluator')=='0.18.0'
    hashes=pd.read_csv(args.root/'reference_hashes.csv').sort_values('n',ascending=False)
    tasks=[(args.root,args.out,z.data,z.seed,model,z.matrix) for z in hashes.itertuples()
           for model in ['RF','GB','HB']]
    assert len(tasks)==360
    with ProcessPoolExecutor(max_workers=args.workers,initializer=start) as pool:
        manifest=pd.DataFrame(pool.map(run,tasks))
    assert manifest.key.nunique()==360 and manifest.N.sum()==2934000
    manifest.sort_values('key').to_csv(args.out/'manifest.csv',index=False)
    print('JPMML verified 360 PMML files with two input conditions each.')


if __name__=='__main__':
    if not __debug__:
        raise RuntimeError('Enable Python assertions.')
    main()
