"""Link both figures and the estimates in the paper to the evaluation outputs."""
from pathlib import Path
import numpy as np
import pandas as pd

here = Path(__file__).resolve().parent
results = here.parent / 'ensembles' / 'results'


def read(name):
    return pd.read_csv(here / (name + '.csv'))


def primary(df):
    return df[(df.t.astype(str) == '0.5') & (df.inclusive == 0)]


a = primary(pd.read_csv(results / 'alerts.csv'))
assert (len(a), a.N.sum(), a.D.sum(), a.D.gt(0).sum()) == (2880,23472000,8043,787)
assert a[a.D.gt(0)].drop_duplicates(['data','seed','model']).shape[0] == 160
assert a.outsideNear.sum() == 0
ref = a[a.wire == 'd10']
assert ref.nearN[ref.model=='RF'].sum() == 92259
density = read('agreement')
local = (here/'switched.csv').exists()
if local:
    pairs = read('switched')
else:
    grouped = read('crossings')
    pairs = grouped.loc[grouped.index.repeat(grouped['count'])]
for model, stats in [('RF',(55,70,53,0,0)),('GB',(23,20,8,0,0)),('HB',(33,207,738,2,2))]:
    p = ref[ref.model==model]
    o = a[(a.model==model)&(a.wire=='binary32')]
    assert (p.D.gt(0).sum(),p.added.sum(),(p.D-p.added).sum(),o.D.gt(0).sum(),o.D.sum())==stats
    d = pairs[pairs.model==model]
    if local:
        assert ((d.p>.5)!=(d.q>.5)).all() and (d.q>.5).sum()==p.added.sum()
    else:
        assert d.added.sum()==p.added.sum()
    assert len(d)==p.D.sum() and len(d)+density.loc[density.model==model,'count'].sum()==978000

ov = pd.read_csv(results / 'overlap.csv')
u = ov[(ov.settings=='PMML10') & (ov.model=='All')]
assert dict(zip(u.data,u.unique_changed))==dict(Breast=0,Heart=21,Diabetes=24,Support=760)
assert u.unique_changed.sum()==805
nodes = pd.read_csv(results / 'splits.csv')
assert nodes.groupby('engine').nodes.sum().eq(2063270).all()
assert nodes.groupby('engine').above1.sum().to_dict()=={'ONNX':0,'PMML':26920}

case, trees, probes = read('forest_split').iloc[0], read('forest_trees'), read('forest_probe')
assert case.v==case.s and case.w>case.exported_s and len(trees)==100
assert (trees.delta>0).sum()==18 and not (trees.delta<0).any()
np.testing.assert_allclose([trees.native.mean(),trees.pmml.mean()],[case.native_score,case.pmml_score],atol=1e-10)
np.testing.assert_allclose(probes.pmml_score,[case.native_score]*3+[case.pmml_score]*2,atol=1e-10)
if local:
    trace, ranks = read('onnx_paths'), read('ranked_scores')
    assert list(trace.changed_leaves)==[5,9] and list(trace.replay_changed_leaves)==[0,9]
    assert list(ranks.loc[(ranks.p>.5)!=(ranks.q>.5),'priority'])==[236]
    np.testing.assert_allclose(ranks.loc[ranks.priority==236,['p','q']].values[0],
                               trace.loc[trace.seed==2029,['native','onnx']].values[0])
sample = read('sampling')
full = pd.read_csv(results / 'detection_all.csv.gz')
s = primary(full)
s = s[(s.data=='All') & (s.model=='All') & s.rule.isin(sample.rule) & ((s.wire=='All')|(s.B==5))]
pd.testing.assert_frame_equal(sample,s[sample.columns].reset_index(drop=True),rtol=1e-10)
for r,n5,n50 in [('aggregate',755,786),('aware',628,677),('distance',352,693),('scaled',82,353),('random',0,0)]:
    z = sample[(sample.rule==r) & (sample.wire=='All')].set_index('B')
    assert (z.at[5,'reached'],z.at[50,'reached'])==(n5,n50)
    if r=='aggregate':
        np.testing.assert_allclose(z.loc[[5,50],'expected_found'],[1114.119122,3535.548584],atol=.00001)
        assert list((100*z.loc[[5,50],'expected_found']/8043).round(1))==[13.9,44.0]
s = primary(pd.read_csv(results / 'detection_reference.csv.gz'))
s = s[(s.data=='All') & (s.model=='All') & (s.wire=='All') & (s.B==5)].set_index('rule')
assert s.affected.eq(113).all() and list(s.loc[['aggregate','aware','distance'],'reached'])==[105,72,48]
cart = primary(pd.read_csv(results/'cart_checks.csv'))
c = cart[(cart.D>0)&(cart.B==5)]
n = c[c.P>=.95].groupby('rule').size()
assert len(c[c.rule=='aggregate'])==636 and (n['aggregate'],n['aware'],n['distance'])==(569,531,3)
one = primary(pd.read_csv(here.parent/'single_trees'/'results'/'alerts.csv'))
one = one[one.wire=='d10']
assert (one.added.sum(),(one.D-one.added).sum())==(2382,2372)
server = pd.read_csv(results/'http_summary.csv')
server = server[(server.data=='All') & (server.model=='All')].set_index('rule')
assert (server.admitted.sum(),server.rejected.sum())==(108000,2160)
for r in ['aggregate','distance']:
    assert list(server.loc[r,['detected','affected','changed','D']])==[33,35,44,46]

# Check the per-family denominators, fixed choices and secondary analyses.
pol = pd.read_csv(results / 'policies.csv.gz', usecols=['rule','t','inclusive','B','h','c','P'])
z = primary(pol.query("rule=='aggregate' and B==5"))
assert len(z)==787 and z.c.eq(4).all() and z.h.gt(0).sum()==755
assert (z.h.gt(0)==z.P.ge(.95)).all()
summary = primary(full).query("wire=='All' and B==5")
for model,denom,split,score,uniform,ranked in [
        ('RF',384,7,233,275,357),('GB',180,49,17,131,176),('HB',223,26,102,222,222)]:
    row = summary[(summary.model==model)&(summary.data=='All')].set_index('rule')
    assert row.affected.eq(denom).all()
    assert list(row.loc[['scaled','distance','aware','aggregate'],'reached'])==[split,score,uniform,ranked]
    if model=='HB':
        r = row.loc['aggregate']
        assert r.totalD==6913 and round(100*r.expected_found/r.totalD,1)==5.8
    row50 = primary(full).query("wire=='All' and data=='All' and B==50 and rule=='aggregate'")
    assert row50.loc[row50.model==model,'reached'].item()=={'RF':384,'GB':180,'HB':222}[model]
total = summary.query("data=='All' and model=='All'").set_index('rule')
assert list(total.loc[['near_only','rank_near','hybrid'],'reached'])==[605,755,687]
support = summary.query("data=='Support' and model=='All'").set_index('rule')
assert total.at['aggregate','affected'] - support.at['aggregate','affected']==301
for name,n in [('aggregate',286),('aware',220)]:
    assert total.at[name,'reached']-support.at[name,'reached']==n
tri = full.query("wire=='All' and data=='All' and model=='All' and t=='All' and rule=='aggregate' and B==5")
assert sorted(zip(tri.inclusive,tri.affected,tri.reached))==[(0,2896,2746),(1,2939,2783)]
if local:
    check = pd.read_csv(results/'cases.csv').set_index('fit').loc['Diabetes_2028_GB']
    assert round(check.native,3)==0.478 and round(check.pmml_d10,3)==0.518
print('Verified summary estimates and figure inputs for the single trees and ensembles.')
