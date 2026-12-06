"""
Step 9 of methods/5_04_aging_microenvironment_attribution.md: decoding of the brain region from the expression of a cell, from its microenvironment, or
from both (Figure S15E).

Per cell type (8 cell types): at most 3,000 cells per region (regions with at least 300 cells; all 20 sections; numpy default_rng
seed 0). Multinomial logistic regression (C = 0.1, at most 2,000 iterations) on standardised features, 5-fold cross-validation
grouped by mouse, so that the mice of a test fold are never seen in training. Features: `own` = the 300 genes of the cell;
`niche` = the mean expression of its 48 nearest cells; `own+niche` = both. Score: balanced accuracy over regions (chance = 1 / number
of regions).

The fits must converge. The optimum of this model is unique (the penalty makes the loss strictly convex), so a converged fit
does not depend on the solver or on the version of scikit-learn. A fit that stops early does. The script therefore counts every
ConvergenceWarning and exits with an error, without writing the table, if one fit did not converge.

Speed. The expression matrix is read into memory once, the neighbour means are computed with array indexing, and the 24 tasks
(8 cell types x 3 feature sets) run in parallel processes (REGION_JOBS, default 8; each fit then uses one thread). The cells are
drawn before the parallel part, in the fixed order of the cell types, so the sample does not depend on the number of processes.

Input   $DEVO_PAPER_WORK/aging/datasets/aging_h5ct_fwd/{X.npy, nbr_idx48.npy, meta.parquet}   (step 5 of methods/5_01_*.md)
Output  $DEVO_PAPER_WORK/aging/tables/regional/region_decoding.csv   -> source_data/aging/
"""
import os, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "code"))
from common.paths import WORK as _WORK
B = str(_WORK / "aging"); O = f'{B}/tables/regional'; os.makedirs(O, exist_ok=True)
import warnings
import numpy as np, pandas as pd
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import GroupKFold, cross_val_predict
from sklearn.metrics import balanced_accuracy_score
from joblib import Parallel, delayed
CTS=['Astrocyte','Microglia','Oligodendrocyte','OPC','Neuron-Inhibitory','Neuron-Excitatory','Endothelial','Pericyte']
FEATS=['own','niche','own+niche']
m=pd.read_parquet(f'{B}/datasets/aging_h5ct_fwd/meta.parquet',columns=['mouse_id','celltype','subregion'])
X=np.load(f'{B}/datasets/aging_h5ct_fwd/X.npy'); nb=np.load(f'{B}/datasets/aging_h5ct_fwd/nbr_idx48.npy',mmap_mode='r')

# 1. draw the cells of every cell type (one random stream, fixed order of cell types and regions)
rng=np.random.default_rng(0); sel_ct={}
for ct in CTS:
    sel=[]
    for r,ix in m[m.celltype==ct].groupby('subregion').groups.items():
        ix=np.asarray(ix)
        if len(ix)>=300: sel.append(rng.choice(ix,min(3000,len(ix)),replace=False))
    sel_ct[ct]=np.sort(np.concatenate(sel))

# 2. features: own expression, and the mean over the 48 neighbours (neighbours in ascending index order, in blocks of cells)
def niche_mean(idx,block=2000):
    out=np.empty((len(idx),X.shape[1]),dtype=X.dtype)
    for a in range(0,len(idx),block):
        nn=np.sort(np.asarray(nb[idx[a:a+block]]),axis=1)
        out[a:a+block]=X[nn].mean(1)
    return out

def fit(ct,name,F,y,g):
    clf=make_pipeline(StandardScaler(),LogisticRegression(max_iter=2000,C=0.1))
    with warnings.catch_warnings(record=True) as W:
        warnings.simplefilter('always',ConvergenceWarning)
        p=cross_val_predict(clf,F,y,groups=g,cv=GroupKFold(5))
    nc=sum(issubclass(w.category,ConvergenceWarning) for w in W)
    return dict(celltype=ct,features=name,n_regions=len(set(y)),n_cells=len(y),bal_acc=balanced_accuracy_score(y,p),not_converged=nc)

tasks=[]
for ct in CTS:
    idx=sel_ct[ct]; y=m.subregion.values[idx]; g=m.mouse_id.values[idx]
    own=X[idx]; niche=niche_mean(idx)
    for name,F in zip(FEATS,[own,niche,np.hstack([own,niche])]): tasks.append((ct,name,F,y,g))
del X
# 3. the 24 cross-validated fits, in parallel processes; the order of the rows is the order of the tasks
rows=Parallel(n_jobs=int(os.environ.get('REGION_JOBS','8')))(delayed(fit)(*t) for t in tasks)
R=pd.DataFrame(rows); notconv=int(R.not_converged.sum())
for r in rows:
    if r['not_converged']: print(f"NOT CONVERGED: {r['celltype']} {r['features']}: {r['not_converged']} warning(s)", flush=True)
if notconv: sys.exit(f'{notconv} fit(s) did not converge; the table was not written')
R=R.drop(columns='not_converged'); R.to_csv(f'{O}/region_decoding.csv',index=False)
print(R.pivot(index='celltype',columns='features',values='bal_acc').round(3).assign(chance=R.groupby('celltype').n_regions.first().rdiv(1).round(3)))
