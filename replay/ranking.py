"""Priority lists only. Target probabilities and outcome labels have no interface here."""
import sys
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"ensembles"))
from ensemble_select import first, order, exclude


def rank(trace,t,wire,mode='source'):
    p=trace['native']
    before=p>t
    by_score=order(np.abs(p-t))
    if mode=='closest':
        return by_score
    if mode=='random':
        return np.array([],dtype=int)
    # Wire IDs tl32 and tl16 denote inputs narrowed before GTIL (double output).
    onnx=wire in ('binary32','half')
    field={'source':'sim','joint':'joint','split':'split','input_all':'sim','joint_all':'joint'}[mode]
    signal=(trace[field+'_'+wire]>t)!=before
    rounding=onnx & ((p.astype('f').astype(float)>t)!=before)
    accum=onnx & ((trace['sum32_'+wire]>t)!=before)
    reserved=first(signal,rounding,accum)
    if mode.endswith('_all'):
        reserved=np.r_[by_score[signal[by_score]],reserved[~signal[reserved]]]
    flags=exclude(trace['near_'+wire],reserved)
    return np.r_[reserved,by_score[flags[by_score]]]
