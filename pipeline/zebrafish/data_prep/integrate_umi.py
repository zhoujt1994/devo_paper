"""
Step 3 of methods/4b_01_zebrafish_atlas_and_designs.md. Sequencing-depth regression of the control PCA (significant PCs). Each PC is regressed on log10(n.umi) by ordinary least
squares on the control cells, and the fitted slope term is subtracted from every cell. This is the `umi` mode of the original
script; its two batch-integration modes were started and cancelled and are not part of the chain.
The result is used only to rank the knockouts by effect size (steps 3 and 4 of methods/4b_01_zebrafish_atlas_and_designs.md).

Inputs:  $DEVO_PAPER_WORK/zebrafish/data/zscape_1925_lognorm.h5ad, $DEVO_PAPER_WORK/zebrafish/embedding/{ctrl_pca.joblib, X_ctrlpca.npy} (step 2 of methods/4b_01_zebrafish_atlas_and_designs.md)
Outputs: $DEVO_PAPER_WORK/zebrafish/embedding/X_pca_umi.npy (all cells, row order of the h5ad)
Usage: python pipeline/zebrafish/data_prep/integrate_umi.py     (resources used: 8 CPU, 48 GB, 31 s)
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "code"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))      # pipeline/zebrafish: zscape_common
from common.paths import DATA, WORK, SRC
import zscape_common as ZC
B = ZC.B
import os, time, numpy as np, pandas as pd, anndata as ad
E = f'{B}/embedding'
mode = 'umi'; t0 = time.time()
def log(*a): print(f'[{time.time()-t0:6.0f}s]', *a, flush=True)
import joblib
a = ad.read_h5ad(f'{B}/data/zscape_1925_lognorm.h5ad', backed='r'); obs = a.obs
ns = joblib.load(f'{E}/ctrl_pca.joblib')['n_sig']
P = np.load(f'{E}/X_ctrlpca.npy', mmap_mode='r')[:, :ns].astype(np.float64)
ctrl = obs['is_control'].values.astype(bool)
cidx = np.where(ctrl)[0]
x = np.log10(obs['n.umi'].values.astype(float)); xc = x[cidx]
beta = ((xc - xc.mean())[:, None] * (P[cidx] - P[cidx].mean(0))).sum(0) / ((xc - xc.mean())**2).sum()
out = P - (x - xc.mean())[:, None] * beta[None]
log('umi slope |beta| top5', np.round(np.abs(beta)[:5], 3))
np.save(f'{E}/X_pca_{mode}.npy', out.astype(np.float32))
log('INTEGRATE_DONE', mode, out.shape)
