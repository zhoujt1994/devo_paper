"""Table of Figure S14C: prediction error at the ages of the held-out mice only.

For every method, the value at each training age is replaced by the real value, so that the trajectories differ only at the held-out
ages. Score 1: Pearson r over ages (start excluded, as in Figure 5E) per group x gene, median over genes per group, then median over
groups. Score 2: mean absolute error at each held-out age (Figure S14C).
Two references are built from the real training sections only: 'previous training section' (carry the last training age before the
held-out age) and 'interpolate neighbors' (linear in age between the training sections on both sides; for the last age of a rollout,
extrapolate from the two previous training ages). Figure S14C draws the three methods and not the two references.

Input   source_data/aging/d_trajectories.csv
Output  panels/FigureS14/{heldout_substitution_mae.csv, heldout_substitution_r.csv} (a copy of the first is in source_data/aging/)
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))               # code/
from common.paths import SRC, out as out_path

import pandas as pd, numpy as np
d=pd.read_csv(SRC/'aging'/'d_trajectories.csv',dtype={'start':str,'mouse':str})
base=d[d.model=='LR'][['start','niche','gene','age','held','real']].copy()
refs=[]
for (s,n,g),x in base.groupby(['start','niche','gene']):
    x=x.sort_values('age'); tr=x[~x.held]
    for _,row in x[x.held].iterrows():
        lo=tr[tr.age<row.age]; hi=tr[tr.age>row.age]
        prev=lo.real.iloc[-1] if len(lo) else np.nan
        if len(lo) and len(hi): a0,v0,a1,v1=lo.age.iloc[-1],lo.real.iloc[-1],hi.age.iloc[0],hi.real.iloc[0]
        elif len(lo)>=2: a0,v0,a1,v1=lo.age.iloc[-2],lo.real.iloc[-2],lo.age.iloc[-1],lo.real.iloc[-1]
        else: a0=None
        interp=v0+(v1-v0)*(row.age-a0)/(a1-a0) if a0 is not None else np.nan
        refs+= [dict(start=s,niche=n,gene=g,age=row.age,model='Ref: previous training section',pred=prev),
                dict(start=s,niche=n,gene=g,age=row.age,model='Ref: interpolate neighbors',pred=interp)]
refs=pd.DataFrame(refs).merge(base,on=['start','niche','gene','age'])
allm=pd.concat([d[['start','niche','gene','age','held','real','pred','model']],refs[['start','niche','gene','age','held','real','pred','model']]])
# references: fill training ages too (with real) so r is computed the same way
out=[]
for m in allm.model.unique():
    x=base.merge(allm[(allm.model==m)&allm.held][['start','niche','gene','age','pred']],on=['start','niche','gene','age'],how='left')
    x['v']=np.where(x.held,x.pred,x.real); x['model']=m; out.append(x)
X=pd.concat(out)
def r(g): 
    return np.corrcoef(g.v,g.real)[0,1] if g.real.std()>0 and g.v.std()>0 else np.nan
R=X.groupby(['model','start','niche','gene']).apply(r,include_groups=False).rename('r').reset_index()
Rg=R.groupby(['model','start','niche']).r.median().groupby(['model','start']).median().unstack().round(3)
E=X[X.held].assign(e=lambda z:(z.v-z.real).abs()).groupby(['model','start','age']).e.mean().unstack([1,2]).round(3)
print('r over ages, training ages = real for every method (median over genes, then groups):'); print(Rg)
print('\nmean absolute error at each held-out age (log expression units):'); print(E)
Rg.to_csv(out_path('FigureS14','heldout_substitution_r.csv')); E.to_csv(out_path('FigureS14','heldout_substitution_mae.csv'))
