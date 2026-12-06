"""
Step 4 of methods/5_05_aging_regional_rate.md: predicted against real rate of aging per cell type x region (Figure 5K).

Age score of a group mean = mean over the 50 age genes of sign_g * x_g / sd_g (sign = sign of the sum over the two batches of the
Spearman correlation between age and the section mean over the training mice; sd over 200,000 cells of the training mice, seed 0).
For the two long rollouts (start mouse 7, batch A; start mouse 57, batch B) and every group (cell type x region, at least 20 cells
in the real section), the age score of the real group mean and of the predicted group mean of each model at every age of the
rollout; the model trajectories start at the real start section. Slope of the score against age by least squares (start included),
per 10 months, for the groups that are present at all ages in the real data and in both models. Within each cell type with at
least 4 regions: Pearson r across regions between predicted and real slopes, and the ratio of their SD.
Linear sc is not scored: its slope is one value per cell type and gene (step 2 of methods/5_03_*.md), so its slope of the age score is the same in every
region by construction.

Input   $DEVO_PAPER_WORK/aging/datasets/aging_h5ct_fwd/{X.npy, meta.json, meta.parquet} (step 5 of methods/5_01_*.md);
        results/aging_rollout_h5ct/aging_h5ct_latent_{sp,nosp}_ot50/rollout_dump.pkl (step 3 of methods/5_02_*.md);
        tables/aging/d_trajectories.csv (step 3 of methods/5_03_*.md; only the list of the 50 age genes is read)
Output  $DEVO_PAPER_WORK/aging/tables/regional/{regional_aging_scores.csv, regional_aging_slopes.csv,
        regional_aging_slope_agreement.csv}   (the last two -> source_data/aging/)
"""
import os, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "code"))
from common.paths import WORK as _WORK
B = str(_WORK / "aging"); O = f'{B}/tables/regional'; os.makedirs(O, exist_ok=True)
import pickle, json, numpy as np, pandas as pd
META=json.load(open(f'{B}/datasets/aging_h5ct_fwd/meta.json')); GENES=eval(META['genes']) if isinstance(META['genes'],str) else META['genes']
secs=eval(META['sections']) if isinstance(META['sections'],str) else META['sections']; AGE={k:float(v['age']) for k,v in secs.items()}
HELD=set(META['heldout_sections'])
X=np.load(f'{B}/datasets/aging_h5ct_fwd/X.npy',mmap_mode='r')
_M=pd.read_parquet(f'{B}/datasets/aging_h5ct_fwd/meta.parquet',columns=['mouse_id','niche']); mouse=_M.mouse_id.astype(str).values; niche=_M.niche.astype(str).values
d=pd.read_csv(f'{B}/tables/aging/d_trajectories.csv',usecols=['gene']).gene.unique()
AG=list(d); ai=np.array([GENES.index(g) for g in AG]); assert len(ai)==50
# sign and sd from training mice: section mean per gene, Spearman with age within batch, summed over the two batches
tr=[s for s in AGE if s not in HELD]
rng=np.random.default_rng(0); tri=np.where(np.isin(mouse,tr))[0]; samp=np.sort(rng.choice(tri,200000,replace=False))
sd=np.asarray(X[samp][:,ai]).std(0)
batch={k:v['batch'] for k,v in secs.items()}
from scipy.stats import spearmanr
sm={s:np.asarray(X[np.where(mouse==s)[0]][:,ai]).mean(0) for s in tr}
sign=np.zeros(50)
for b in 'AB':
    ss=[s for s in tr if batch[s]==b]; M=np.stack([sm[s] for s in ss]); a=[AGE[s] for s in ss]
    sign+=np.array([spearmanr(a,M[:,j])[0] for j in range(50)])
sign=np.sign(sign)
score=lambda v: float((sign*v[ai]/sd).mean()) if len(v)==len(GENES) else float((sign*v/sd).mean())
# real group means per section
rows=[]
LONG={'7':['7','11','14','19','30','33','38','42','46'],'57':['57','61','70','75','80','86','93']}
for st,path in LONG.items():
    for s in path:
        idx=np.where(mouse==s)[0]; nn=niche[idx]; Xs=np.asarray(X[idx])
        for g in np.unique(nn):
            k=nn==g
            if k.sum()>=20: rows.append(dict(start=st,mouse=s,age=AGE[s],niche=g,model='Real',score=score(Xs[k].mean(0)),n=int(k.sum())))
R=pd.DataFrame(rows)
for arm,lab in [('sp','Devo spatial'),('nosp','Devo no spatial')]:
    D=pickle.load(open(f'{B}/results/aging_rollout_h5ct/aging_h5ct_latent_{arm}_ot50/rollout_dump.pkl','rb'))
    G=D['genes']; gi=None
    for (st,key,tgt),v in D['steps'].items():
        if st not in LONG or 'DEVO' not in key: continue
        for g,mu in v['niche_means'].items():
            mu=np.asarray(mu)
            val=score(mu) if len(mu)==len(GENES) else float((sign*mu[[G.index(x) for x in AG]]/sd).mean())
            R=pd.concat([R,pd.DataFrame([dict(start=st,mouse=tgt,age=AGE[tgt],niche=g,model=lab,score=val)])])
R['celltype']=R.niche.str.split(' in ').str[0]; R['region']=R.niche.str.split(' in ').str[1]
# model start point = real start
starts=R[(R.model=='Real')&(R.mouse==R.start)]
R=pd.concat([R]+[starts.assign(model=m) for m in ['Devo spatial','Devo no spatial']])
R.to_csv(f'{O}/regional_aging_scores.csv',index=False)
# groups present in real at all ages of the rollout and in both models
out=[]
for (st,g),x in R.groupby(['start','niche']):
    ok=all(len(x[x.model==m])==len(LONG[st]) for m in ['Real','Devo spatial','Devo no spatial'])
    if not ok: continue
    for m in ['Real','Devo spatial','Devo no spatial']:
        y=x[x.model==m].sort_values('age'); out.append(dict(start=st,niche=g,celltype=g.split(' in ')[0],region=g.split(' in ')[1],model=m,slope=np.polyfit(y.age,y.score,1)[0]*10))
S=pd.DataFrame(out).pivot_table(index=['start','celltype','region'],columns='model',values='slope').reset_index()
S.to_csv(f'{O}/regional_aging_slopes.csv',index=False)
res=[]
for (st,ct),x in S.groupby(['start','celltype']):
    if len(x)<4: continue
    for m in ['Devo spatial','Devo no spatial']:
        res.append(dict(start=st,celltype=ct,model=m,n_regions=len(x),r=np.corrcoef(x[m],x.Real)[0,1],
                        sd_ratio=x[m].std()/x.Real.std()))
T=pd.DataFrame(res); T.to_csv(f'{O}/regional_aging_slope_agreement.csv',index=False)
print('within cell type, across regions: r between predicted and real age-score slope (per 10 months)')
print(T.pivot_table(index=['start','celltype'],columns='model',values=['r','sd_ratio']).round(2).to_string())
print('\nmedian over cell types:'); print(T.groupby(['start','model'])[['r','sd_ratio']].median().round(2))
key=S[S.celltype.isin(['Astrocyte','Microglia','Oligodendrocyte','Neuron-Inhibitory'])]
print('\nslopes (age score per 10 months):'); print(key.round(3).to_string(index=False))
