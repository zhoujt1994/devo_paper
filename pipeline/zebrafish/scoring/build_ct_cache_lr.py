"""Step 1 of methods/4b_03_zebrafish_heldout_combinations.md. Cell-type classifiers for the common scorer (cache key 'lr'), one per measured target condition: the reference
of a prediction is the measured cells of its target. Basis = the control-only z-score -> PCA of step 2 of methods/4b_01_zebrafish_atlas_and_designs.md, significant PCs,
padded to all 1,925 genes. Classifier = multinomial LogisticRegression(C=1, lbfgs, max_iter 500) fitted on <= 50,000 cells
of the condition (seed 0). Labels = cell_type_broad (lower case).

Inputs:  $DEVO_PAPER_WORK/zebrafish/embedding/ctrl_pca.joblib (step 2 of methods/4b_01_zebrafish_atlas_and_designs.md), $DEVO_PAPER_WORK/zebrafish/data/zscape_1925_lognorm.h5ad
Outputs: $DEVO_PAPER_WORK/zebrafish/embedding/ct_lr_cache/zscape_<cond>.joblib = {scaler, pca, n_sig, lr, real_ct, n_fit}
Usage: python pipeline/zebrafish/scoring/build_ct_cache_lr.py $(cat pipeline/zebrafish/configs/ct_lr_cache_conditions.txt)
       (86 conditions: every target of tests.csv and its embryo half "#B"; resources used: 4 CPU, 24 GB, about 1 min per condition)
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "code"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))      # pipeline/zebrafish: zscape_common
from common.paths import DATA, WORK, SRC
import zscape_common as ZC
B = ZC.B
import sys, os, copy, numpy as np, joblib
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
E = f'{B}/embedding'; OUT = f'{E}/ct_lr_cache'; os.makedirs(OUT, exist_ok=True)
m = joblib.load(f'{E}/ctrl_pca.joblib'); var = np.asarray(ZC.adata().var_names); keep = np.isin(var, m['genes_kept'])
sc = StandardScaler(); sc.mean_ = np.zeros(len(var)); sc.scale_ = np.ones(len(var)); sc.var_ = np.ones(len(var))
sc.mean_[keep] = m['scaler'].mean_; sc.scale_[keep] = m['scaler'].scale_; sc.var_[keep] = m['scaler'].var_
sc.n_features_in_ = len(var); sc.n_samples_seen_ = m['scaler'].n_samples_seen_; sc.with_mean = sc.with_std = True; sc.copy = True
pca = copy.deepcopy(m['pca']); comp = np.zeros((pca.n_components_, len(var)), pca.components_.dtype); comp[:, keep] = pca.components_
pca.components_ = comp; pca.mean_ = np.zeros(len(var)); pca.mean_[keep] = m['pca'].mean_; pca.n_features_in_ = len(var)
for cond in sys.argv[1:]:
    X, ct, _ = ZC.load_condition(cond)
    pc = pca.transform(sc.transform(X))[:, :m['n_sig']].astype(np.float32)
    rng = np.random.default_rng(0); fit = rng.choice(len(pc), min(50000, len(pc)), replace=False)
    lr = LogisticRegression(C=1.0, max_iter=500).fit(pc[fit], ct[fit])
    joblib.dump(dict(scaler=sc, pca=pca, n_sig=m['n_sig'], lr=lr, real_ct=ct, n_fit=len(fit)), f'{OUT}/zscape_{cond}.joblib')
    print('wrote', cond, pc.shape, 'train acc', round(float((lr.predict(pc[fit]) == ct[fit]).mean()), 3), flush=True)
print('LRCACHE_DONE', len(sys.argv) - 1)
