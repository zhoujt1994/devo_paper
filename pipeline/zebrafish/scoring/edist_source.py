"""Step 7 of methods/4b_03_zebrafish_heldout_combinations.md. Energy distance of each prediction to its source cells, the companion of edist_ctrlpca of step 2 of methods/4b_03_zebrafish_heldout_combinations.md (distance to the
measured target cells). Same definition and space: 2E|x-y|^2 - E|x-x'|^2 - E|y-y'|^2 in the control PCA, significant PCs.
Source reference = <= 2,500 source cells drawn with rng seed 0 (not the seed-1000 cells that the models and the copy
reference received, so the copy reference is not exactly 0). Row 'measured' = the measured target cells (<= 2,500, seed 0)
against the source: how far the measured cells moved.

Inputs:  the manifests and predictions of step 2 of methods/4b_03_zebrafish_heldout_combinations.md, $DEVO_PAPER_WORK/zebrafish/embedding/{ctrl_pca.joblib, X_ctrlpca.npy}
Outputs: $DEVO_PAPER_WORK/zebrafish/scores_v3/edist_source.csv (stored as source_data/zebrafish/edist_source.csv)
Usage: python pipeline/zebrafish/scoring/edist_source.py 2_H1xS2 7_H4xS2     (resources used: 4 CPU, 16 GB, about 5 min)
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "code"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))      # pipeline/zebrafish: zscape_common
from common.paths import DATA, WORK, SRC
import zscape_common as ZC
B = ZC.B
import os, glob, numpy as np, pandas as pd, joblib
os.makedirs(f'{B}/scores_v3', exist_ok=True)
m = joblib.load(f'{B}/embedding/ctrl_pca.joblib'); ns = m['n_sig']; a = ZC.adata(); keep = np.isin(np.asarray(a.var_names), m['genes_kept'])
proj = lambda X: m['pca'].transform(m['scaler'].transform(X[:, keep]))[:, :ns].astype(np.float64)
P_all = np.load(f'{B}/embedding/X_ctrlpca.npy', mmap_mode='r')
def ed(x, y):
    mm = lambda u, v: float(((u**2).sum(1)[:, None] + (v**2).sum(1)[None, :] - 2 * u @ v.T).mean()); return 2 * mm(x, y) - mm(x, x) - mm(y, y)
def ref(c, rng): ix = ZC.rows_of(c); return np.asarray(P_all[np.sort(rng.choice(ix, min(2500, len(ix)), replace=False)), :ns], np.float64)
rows = []
for test in sys.argv[1:]:
    M = []
    for f in [f'{B}/baselines/manifests_v3/{test}.txt'] + sorted(glob.glob(f'{B}/models/manifests/{test}__*.txt')):
        if os.path.exists(f): M += [l.strip().split('|') for l in open(f) if l.strip()]
    M = pd.DataFrame(M, columns=['tag', 'target', 'source']).drop_duplicates(); M = M[~M.target.str.contains('#')]
    rng = np.random.default_rng(0); S, Tg = {}, {}
    for r in M.itertuples():
        if r.source not in S: S[r.source] = ref(r.source, rng)
        if r.target not in Tg:
            Tg[r.target] = ref(r.target, rng)
            rows.append(dict(test=test, tag='measured', target=r.target, source=r.source, edist_source=ed(Tg[r.target], S[r.source]), edist_target=0.0))
        pc = proj(np.load(f'{B}/predictions_v3/pred_{r.tag}_{r.target}_unknown.npy'))
        rows.append(dict(test=test, tag=r.tag, target=r.target, source=r.source, edist_source=ed(pc, S[r.source]), edist_target=ed(pc, Tg[r.target])))
    print(test, len(M), flush=True)
D = pd.DataFrame(rows); assert len(D); D.to_csv(f'{B}/scores_v3/edist_source.csv', index=False); print('EDIST_SOURCE_DONE', len(D))
