"""Step 2 of methods/6_01_lung_dataset_pairs_training_prediction.md: the AnnData that moscot reads.

X = the 1,500-gene expression of step 1 of methods/6_01_*.md, with spot coordinates, the ordinal stage and a 50-component PCA. Gene-set scores
(proliferation, apoptosis and five further programmes) are computed with scanpy on the full gene matrix and stored in obs.
Runs in the moscot environment.

Input   $DEVO_PAPER_WORK/lung/datasets/lung_npy/ (step 1 of methods/6_01_*.md), $DEVO_PAPER_DATA/lung/{lung_progress.h5ad, lung_visium_tacco.h5ad}
Output  $DEVO_PAPER_WORK/lung/datasets/lung_moscot/lung_moscot.h5ad
"""
import os, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "code"))
from common.paths import DATA as _DATA, WORK as _WORK
WORK = str(_WORK / "lung")   # run directory of the lung chain: datasets/, results/, tables/, <run>/
import os
for v in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'): os.environ.setdefault(v,'8')
import json, time, warnings
import numpy as np, pandas as pd, scipy.sparse as sp, anndata as ad, scanpy as sc
warnings.filterwarnings('ignore')
t0=time.time(); log=lambda m: print(f"[{time.time()-t0:6.0f}s] {m}", flush=True)

R=f'{WORK}/datasets/lung_npy'
OUT=os.environ.get('DEVO_MOSCOT_OUT',f'{WORK}/datasets/lung_moscot')
os.makedirs(OUT, exist_ok=True)
meta=json.load(open(f'{R}/meta.json')); ORD=meta['stages']
M=pd.read_parquet(f'{R}/meta.parquet'); XY=np.load(f'{R}/xy.npy'); Xh=np.load(f'{R}/X.npy')

log("loading full-gene counts for pathway scoring")
P=str(_DATA / 'lung')
a=ad.read_h5ad(f'{P}/lung_progress.h5ad')
# replicate 37_preprocess_lung_npy.py EXACTLY: intersect with the TACCO
# deconvolution table first, THEN drop Normal -- otherwise row order diverges.
b=ad.read_h5ad(f'{P}/lung_visium_tacco.h5ad', backed='r')
common=a.obs_names.intersection(b.obs_names)
a=a[common].copy()
a.obs['stage']=a.obs['stage'].astype(str)
a=a[a.obs.stage.isin(ORD)].copy()
assert a.n_obs==len(M), f"row mismatch {a.n_obs} vs {len(M)}"
sc.pp.normalize_total(a,target_sum=1e4); sc.pp.log1p(a)

from moscot.utils.data import proliferation_markers, apoptosis_markers
SETS={'proliferation':list(proliferation_markers('human')),
      'apoptosis':list(apoptosis_markers('human')),
      'EMT':['VIM','FN1','CDH2','SNAI1','SNAI2','ZEB1','ZEB2','TWIST1','SPARC','COL1A1','COL1A2','TIMP1','SERPINE1','MMP2','MMP9','ITGB1'],
      'hypoxia':['VEGFA','SLC2A1','CA9','LDHA','PGK1','ADM','NDRG1','ANKRD37','BNIP3','HK2','ALDOA','ENO1','P4HA1','PDK1'],
      'alveolar':['SFTPC','SFTPB','SFTPA1','SFTPA2','NAPSA','NKX2-1','AGER','PDPN','SCGB1A1','SCGB3A2','SFTPD'],
      'immune_evasion':['CD274','PDCD1LG2','IDO1','LGALS9','HLA-A','HLA-B','HLA-C','B2M','TAP1','TAP2'],
      'invasion':['MMP1','MMP7','MMP11','MMP14','PLAU','PLAUR','LOX','LOXL2','TNC','POSTN','CTHRC1']}
for k,v in SETS.items():
    present=[g for g in v if g in a.var_names]
    sc.tl.score_genes(a, present, score_name=k)
    log(f"  {k:<16s} {len(present):>3}/{len(v)} genes  score {a.obs[k].mean():+.3f} +- {a.obs[k].std():.3f}")

log("assembling moscot AnnData (X = 1500 HVG)")
A=ad.AnnData(X=Xh, obs=M.copy())
A.var_names=meta['genes']; A.obsm['spatial']=XY.astype(np.float64)
for k in SETS: A.obs[k]=a.obs[k].values
A.obs['stage']=pd.Categorical(A.obs.stage, categories=ORD, ordered=True)
A.obs['si']=A.obs.stage.cat.codes.astype(int)          # ordinal time for moscot
A.obs['si']=A.obs['si'].astype('category')
sc.pp.pca(A, n_comps=50)
A.write(f'{OUT}/lung_moscot.h5ad')
log(f"wrote {OUT}/lung_moscot.h5ad  {A.shape}  obsm={list(A.obsm)}")
