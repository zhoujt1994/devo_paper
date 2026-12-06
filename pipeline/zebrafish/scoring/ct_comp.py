"""Step 2 of methods/4b_05_zebrafish_tissue_defects.md. Cell-type composition and per-gene effects of the predictions of one test. Cell-type assignment: 1-NN in the control
PCA (significant PCs) against <= 300,000 cells of the training conditions of the held-out set (rng seed 0), label =
cell_type_broad. Measured composition = all cells of k@t; control = plate-matched control@t. One row set per prediction
file (model seeds and the 3 draws of the references are kept apart).
The second table holds the pseudobulk effects of the 50 genes selected on embryo half A (rule of step 6 of methods/4b_03_zebrafish_heldout_combinations.md).

Inputs:  the manifests and predictions of step 2 of methods/4b_03_zebrafish_heldout_combinations.md, $DEVO_PAPER_WORK/zebrafish/embedding/{ctrl_pca.joblib, X_ctrlpca.npy}, $DEVO_PAPER_WORK/zebrafish/splits/v3/
Outputs: $DEVO_PAPER_WORK/zebrafish/scores_v3/ct_comp/<test>_prop.csv, <test>_deg.csv (7_H4xS2_deg.csv is stored as source_data/zebrafish/ct_comp_7_H4xS2_deg.csv)
Usage: python pipeline/zebrafish/scoring/ct_comp.py 7_H4xS2      (resources used: 10 CPU, 40 GB, 2 min)
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "code"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))      # pipeline/zebrafish: zscape_common
from common.paths import DATA, WORK, SRC
import zscape_common as ZC
B = ZC.B
import sys, os, glob, json, numpy as np, pandas as pd, joblib
from pynndescent import NNDescent
test = sys.argv[1]
M = []
for f in [f'{B}/baselines/manifests_v3/{test}.txt'] + sorted(glob.glob(f'{B}/models/manifests/{test}__*.txt')):
    if os.path.exists(f): M += [l.strip().split('|') for l in open(f) if l.strip()]
M = pd.DataFrame(M, columns=['tag', 'target', 'source']).drop_duplicates()
M = M[~M.target.str.contains('#') & ~M.tag.str.contains('_es')]
m = joblib.load(f'{B}/embedding/ctrl_pca.joblib'); ns = m['n_sig']
a = ZC.adata(); keep = np.isin(np.asarray(a.var_names), m['genes_kept']); genes = np.asarray(a.var_names)
proj = lambda X: m['pca'].transform(m['scaler'].transform(X[:, keep]))[:, :ns].astype(np.float32)
P_all = np.load(f'{B}/embedding/X_ctrlpca.npy', mmap_mode='r'); lab = a.obs['cell_type_broad'].astype(str).values
plate = np.array([e.split('_')[2] for e in a.obs['Oligo'].astype(str).values])
T = pd.read_csv(f'{B}/splits/v3/tests.csv'); hold = T[T.test == test].holdout.iloc[0]
train = json.load(open(f'{B}/splits/v3/{hold}.json'))['train']
rng = np.random.default_rng(0); tr = np.where(np.isin(ZC._A['cid'], train))[0]; tr = np.sort(rng.choice(tr, min(300000, len(tr)), replace=False))
idx = NNDescent(np.ascontiguousarray(P_all[tr, :ns]).astype(np.float32), n_neighbors=30, random_state=0, n_jobs=-1); idx.prepare()
PBc = lambda ix: np.asarray(a.X[ix].mean(0)).ravel().astype(np.float64)
prop, deg = [], []
for tgt, g in M.groupby('target'):
    k, h = tgt.split('@'); ix = ZC.rows_of(tgt)
    ctrl = f'control@{h}~' + '+'.join(sorted(set(plate[ix]))); cix = ZC.rows_of(ctrl)
    for what, labs in (('measured', lab[ix]), ('control', lab[cix])):
        for c, v in pd.Series(labs).value_counts(normalize=True).items():
            prop.append(dict(test=test, target=tgt, source='', tag=what, ct=c, p=v))
    C = PBc(cix); eA, eB, eF = PBc(ZC.rows_of(tgt + '#A')) - C, PBc(ZC.rows_of(tgt + '#B')) - C, PBc(ix) - C
    top = np.argsort(-np.abs(eA))[:50]
    for i in top: deg.append(dict(test=test, target=tgt, tag='measured_B', gene=genes[i], eff=eB[i], effA=eA[i], effF=eF[i]))
    for x in g.itertuples():
        X = np.load(f'{B}/predictions_v3/pred_{x.tag}_{x.target}_unknown.npy')
        pl = lab[tr][idx.query(np.ascontiguousarray(proj(X)), k=1)[0][:, 0]]
        for c, v in pd.Series(pl).value_counts(normalize=True).items():
            prop.append(dict(test=test, target=tgt, source=x.source, tag=x.tag, ct=c, p=v))
        d = X.mean(0).astype(np.float64) - C
        for i in top: deg.append(dict(test=test, target=tgt, tag=x.tag, gene=genes[i], eff=d[i], effA=np.nan, effF=np.nan))
os.makedirs(f'{B}/scores_v3/ct_comp', exist_ok=True)
pd.DataFrame(prop).to_csv(f'{B}/scores_v3/ct_comp/{test}_prop.csv', index=False)
pd.DataFrame(deg).to_csv(f'{B}/scores_v3/ct_comp/{test}_deg.csv', index=False)
print('CT_COMP_DONE', test, M.target.nunique(), len(M))
