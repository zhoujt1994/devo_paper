"""Step 2 of methods/4b_01_zebrafish_atlas_and_designs.md. Control-only PCA embedding of the atlas. First part (labels, PCA, projection) of the original script; the label-transfer
diagnostics and the t-SNE figures that followed in the original are not part of the chain and are not included.

Recipe: 1,925-gene lognorm panel -> drop genes with zero variance in the controls -> z-score (fit on control cells) -> PCA(100,
randomized, seed 0) fit on control cells only -> number of PCs by ALLCools significant_pc_test (p 0.1, 50,000 cells) ->
project all cells.
The script also rewrites zscape_1925_lognorm.h5ad once: the cell-type labels of zesta.h5ad replace those of the atlas file
(the atlas versions are kept as `*_trapnell`), and the columns `ko` and `hpf` are added. Every later step needs these columns.

Inputs:  $DEVO_PAPER_WORK/zebrafish/data/zscape_1925_lognorm.h5ad (step 1 of methods/4b_01_zebrafish_atlas_and_designs.md), $DEVO_PAPER_DATA/zscape/zesta.h5ad
Outputs: $DEVO_PAPER_WORK/zebrafish/data/zscape_1925_lognorm.h5ad (labels added), $DEVO_PAPER_WORK/zebrafish/embedding/ctrl_pca.joblib {scaler, pca, n_sig, genes_kept},
         $DEVO_PAPER_WORK/zebrafish/embedding/X_ctrlpca.npy (all cells, 100 PCs, row order of the h5ad)
Usage: python pipeline/zebrafish/data_prep/embed_ctrl_pca.py     (resources used: 16 CPU, 64 GB, 3 min)
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "code"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))      # pipeline/zebrafish: zscape_common
from common.paths import DATA, WORK, SRC
import zscape_common as ZC
B = ZC.B
import os, sys, time, json, numpy as np, pandas as pd, anndata as ad, scipy.sparse as sp, joblib
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.metrics import f1_score
from pynndescent import NNDescent
D = f'{B}/data'; E = f'{B}/embedding'; os.makedirs(E, exist_ok=True)
SEED = 0
rng = np.random.default_rng(SEED); np.random.seed(SEED)
t0 = time.time()
def log(*a): print(f'[{time.time()-t0:7.0f}s]', *a, flush=True)

# ---- 0. canonical labels: the annotations of zesta.h5ad (the atlas file uses older names for about 3% of the cells)
a = ad.read_h5ad(f'{D}/zscape_1925_lognorm.h5ad')
if 'cell_type_broad_trapnell' not in a.obs:
    z = ad.read_h5ad(f'{ZC.DL}/zesta.h5ad', backed='r').obs
    assert (z.index.astype(str) == a.obs_names).all()
    for c in ['cell_type_broad', 'cell_type_sub', 'tissue', 'germ_layer', 'major_group']:
        a.obs[f'{c}_trapnell'] = a.obs[c].astype(str).values
        a.obs[c] = z[c].astype(str).values
    a.obs['ko'] = a.obs['gene1+gene2'].astype(str).str.replace('+negative', '', regex=False)
    a.obs['ko'] = a.obs['ko'].replace({'control': 'control'})
    a.obs['hpf'] = a.obs['timepoint'].astype(float).astype(int)
    a.write_h5ad(f'{D}/zscape_1925_lognorm.h5ad')
    log('rewrote lognorm h5ad with zesta labels')
obs = a.obs
ctrl = obs['is_control'].values.astype(bool)
log('cells', a.n_obs, 'controls', int(ctrl.sum()))

# ---- 1. scaler + PCA on controls
Xc = a.X[np.where(ctrl)[0]].toarray().astype(np.float32)
sd = Xc.std(0); keep = sd > 0
log('genes with nonzero control variance', int(keep.sum()), 'of', a.n_vars)
Xc = Xc[:, keep]
scaler = StandardScaler().fit(Xc)
Zc = scaler.transform(Xc).astype(np.float32); del Xc
pca = PCA(n_components=100, svd_solver='randomized', random_state=SEED).fit(Zc)
Pc = pca.transform(Zc).astype(np.float32); del Zc
log('PCA var explained (100):', float(pca.explained_variance_ratio_.sum()))
from ALLCools.clustering import significant_pc_test
tmp = ad.AnnData(obs=pd.DataFrame(index=np.arange(len(Pc)).astype(str))); tmp.obsm['X_pca'] = Pc
np.random.seed(SEED)
n_sig = int(significant_pc_test(tmp, p_cutoff=0.1, update=False, obsm='X_pca', downsample=50000))
log('significant PCs:', n_sig)
joblib.dump(dict(scaler=scaler, pca=pca, n_sig=n_sig, genes_kept=np.asarray(a.var_names)[keep]), f'{E}/ctrl_pca.joblib')

# ---- 2. project all cells
P = np.zeros((a.n_obs, 100), np.float32)
for s in range(0, a.n_obs, 200000):
    blk = a.X[s:s+200000].toarray().astype(np.float32)[:, keep]
    P[s:s+200000] = pca.transform(scaler.transform(blk))
np.save(f'{E}/X_ctrlpca.npy', P)
assert np.allclose(P[np.where(ctrl)[0][:1000]], Pc[:1000], atol=1e-3)
log('projected all cells')
