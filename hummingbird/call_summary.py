import pandas as pd
def summarize(x):
 out=x.groupby('key').agg(D=('D','first'),queries=('slot','size'),priority=('priority','sum'))
 for name in ['five','single']:
  delta=abs(x[name]-x.full)
  calc=pd.DataFrame({'key':x.key,'shifted':delta.ne(0),'max_shift':delta,'crossed':(x[name]>.5)!=(x.full>.5),'found':(x[name]>.5)!=(x.source>.5)}).groupby('key')
  for kind in ['shifted','max_shift','crossed','found']:
   out[name+'_'+kind]=calc[kind].max() if kind=='max_shift' else calc[kind].sum()
 out['unequal_calls']=(x.five!=x.single).groupby(x.key).sum()
 return out.reset_index()

if __name__=="__main__":
    import sys
    from pathlib import Path
    folder = Path(sys.argv[1])/'results'
    summarize(pd.read_csv(folder/'batch_scoring.csv',float_precision='round_trip')).to_csv(folder/'call_summary.csv',index=False)
