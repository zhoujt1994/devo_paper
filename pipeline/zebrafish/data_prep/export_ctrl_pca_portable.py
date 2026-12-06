"""
Step 2 of methods/4b_01_zebrafish_atlas_and_designs.md. Export the control PCA of embed_ctrl_pca.py as plain arrays, so that it can be read in the CellFlow environment, where the pickled
scikit-learn objects of ctrl_pca.joblib cannot be loaded reliably. This script was written for this repository; the original
file was exported interactively.

Inputs:  $DEVO_PAPER_WORK/zebrafish/embedding/ctrl_pca.joblib (step 2 of methods/4b_01_zebrafish_atlas_and_designs.md)
Outputs: $DEVO_PAPER_WORK/zebrafish/embedding/ctrl_pca_portable.npz {genes_kept, mean, scale, pca_mean, components, n_sig};
         projection = (((X[:, genes_kept] - mean) / scale - pca_mean) @ components.T)[:, :n_sig]
Usage: python pipeline/zebrafish/data_prep/export_ctrl_pca_portable.py
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "code"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))      # pipeline/zebrafish: zscape_common
from common.paths import DATA, WORK, SRC
import zscape_common as ZC
B = ZC.B
import numpy as np, joblib
m = joblib.load(f'{B}/embedding/ctrl_pca.joblib')
np.savez(f'{B}/embedding/ctrl_pca_portable.npz', genes_kept=np.asarray(m['genes_kept']).astype(str), mean=m['scaler'].mean_, scale=m['scaler'].scale_,
         pca_mean=m['pca'].mean_, components=m['pca'].components_, n_sig=np.int64(m['n_sig']))
print('PORTABLE_DONE', m['pca'].components_.shape, int(m['n_sig']))
