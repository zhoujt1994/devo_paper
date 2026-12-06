"""Step 6 of methods/4b_03_zebrafish_heldout_combinations.md. Knockout effect on the 50 genes with the largest measured effect:
  measured effect on half h = PB(k@t#h) - PB(plate-matched control@t)   [control = hash plates of the target, pooled if
                                                                          < 300 cells: zscape_common.rows_of]
  genes = the 50 with the largest |measured effect| on embryo half A (ZC.HALF_SEED split);  scored on half B
  predicted effect = mean(generated cells) - PB(control)   (references: mean of the pseudobulks of their 3 draws)
  deg50_r = Pearson(pred, measured B) over the 50 genes ; deg50_r2 = 1 - SS_res/SS_tot (no scale refit)
  ceiling = half A as the prediction. The control profile is not projected out.

Inputs:  the manifests and predictions of step 2 of methods/4b_03_zebrafish_heldout_combinations.md, $DEVO_PAPER_WORK/zebrafish/data/zscape_1925_lognorm.h5ad
Outputs: $DEVO_PAPER_WORK/zebrafish/scores_v3/ko_deg/<test>.csv
Usage: python pipeline/zebrafish/scoring/ko_deg.py <test>        (resources used: 4 CPU, 16 GB, 40 s per test)
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "code"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))      # pipeline/zebrafish: zscape_common
from common.paths import DATA, WORK, SRC
import zscape_common as ZC
B = ZC.B
import sys, os, glob, numpy as np, pandas as pd
from scipy.stats import pearsonr
test = sys.argv[1]; TOPN = 50
a = ZC.adata(); X = a.X; _pb = {}
def PB(c):
    if c not in _pb: _pb[c] = np.asarray(X[ZC.rows_of(c)].mean(0)).ravel().astype(np.float64)
    return _pb[c]
plate = np.array([e.split('_')[2] for e in a.obs['Oligo'].astype(str).values])
def r_(x, y): return float(pearsonr(x, y)[0]) if np.std(x) > 1e-9 and np.std(y) > 1e-9 else 0.0
def r2_(p, m): return float(1 - ((m - p) ** 2).sum() / ((m - m.mean()) ** 2).sum())
M = []
for f in [f'{B}/baselines/manifests_v3/{test}.txt'] + sorted(glob.glob(f'{B}/models/manifests/{test}__*.txt')):
    if os.path.exists(f): M += [l.strip().split('|') for l in open(f) if l.strip()]
M = pd.DataFrame(M, columns=['tag', 'target', 'source']).drop_duplicates()
M['base'] = M.target.str.split('#').str[0]
rows = []
for (tgt, src), g in M.groupby(['base', 'source']):
    k, h = tgt.split('@')
    pl = sorted(set(plate[ZC.rows_of(tgt)]))
    ctrl = f'control@{h}~' + '+'.join(pl)
    C = PB(ctrl); eA, eB = PB(tgt + '#A') - C, PB(tgt + '#B') - C
    top = np.argsort(-np.abs(eA))[:TOPN]
    preds = {}
    for x in g.itertuples():
        meth = x.tag.split('_', 3)[3]
        base = meth.rsplit('_d', 1)[0] if meth.split('_')[-1].startswith('d') and meth.split('_')[-1][1:].isdigit() else meth
        if base == 'ceiling': continue
        preds.setdefault(base, []).append(np.load(f'{B}/predictions_v3/pred_{x.tag}_{x.target}_unknown.npy').mean(0).astype(np.float64))
    preds = {m: np.mean(v, 0) - C for m, v in preds.items()}
    preds['ceiling'] = eA
    for m, d in preds.items():
        rows.append(dict(test=test, target=tgt, source=src, method=m, ko=k, hpf=int(h), control=ctrl,
                         deg50_r=r_(d[top], eB[top]), deg50_r2=r2_(d[top], eB[top])))
os.makedirs(f'{B}/scores_v3/ko_deg', exist_ok=True)
D = pd.DataFrame(rows); assert len(D) and D.target.nunique() == M.base.nunique(), 'missing targets'
D.to_csv(f'{B}/scores_v3/ko_deg/{test}.csv', index=False); print('KO_DEG_DONE', test, len(D), D.target.nunique())
