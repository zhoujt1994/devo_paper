"""Step 4 of methods/4b_03_zebrafish_heldout_combinations.md. Trajectory deviation. For a held-out condition k@t predicted from source s:
  avg_other(s->t) = mean over the training knockouts of the held-out set measured at t of PB(k'@t) - PB(source)   [never a held-out condition]
  avg_ctrl(s->t)  = PB(control@t) - PB(source)                                                          [only if control@t is in training]
  avg_ctrl_plate  = PB(control@t on the hash plates of the target) - PB(source)  (removes the plate shift that the pooled version keeps)
  avg_other_plate = avg_ctrl_plate + mean over training knockouts k' at t of (PB(k'@t) - PB(control@t on the plates of k'))
  measured deviation = (PB(k@t) - PB(source)) - avg ;  predicted deviation = (PB(pred) - PB(source)) - avg
Scores per (prediction, avg): the 50 genes with the largest |measured deviation| are chosen on embryo half A of k@t and scored
on half B: Pearson r and R^2 (1 - SS_res/SS_tot); plus Pearson over all expressed genes (PB >= 0.1 in target or source) on the
full target. The average-trajectory prediction (pred = source + avg) has deviation 0 and scores 0 by construction (a row).
Ceiling = embryo half A as the prediction (scored on half B). Undefined (no training condition at t) -> rows absent, counted.

Inputs:  the manifests and predictions of step 2 of methods/4b_03_zebrafish_heldout_combinations.md, $DEVO_PAPER_WORK/zebrafish/splits/v3/, $DEVO_PAPER_WORK/zebrafish/data/zscape_1925_lognorm.h5ad
Outputs: $DEVO_PAPER_WORK/zebrafish/scores_v3/traj_dev.csv, $DEVO_PAPER_WORK/zebrafish/scores_v3/traj_dev_summary.csv
Usage: python pipeline/zebrafish/scoring/traj_dev.py             (resources used: 4 CPU, 20 GB, about 5 min)
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "code"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))      # pipeline/zebrafish: zscape_common
from common.paths import DATA, WORK, SRC
import zscape_common as ZC
B = ZC.B
import os, glob, json, numpy as np, pandas as pd
os.makedirs(f'{B}/scores_v3', exist_ok=True)
from scipy.stats import pearsonr
a = ZC.adata(); X = a.X; _pb = {}
def PB(c):
    if c not in _pb: _pb[c] = np.asarray(X[ZC.rows_of(c)].mean(0)).ravel().astype(np.float64)
    return _pb[c]
T = pd.read_csv(f'{B}/splits/v3/tests.csv'); rows = []; undefined = []
def r_(x, y): return float(pearsonr(x, y)[0]) if np.std(x) > 1e-9 and np.std(y) > 1e-9 else 0.0   # a flat (avg-trajectory) prediction scores 0, not float noise
def r2_(p, m): return float(1 - ((m - p) ** 2).sum() / ((m - m.mean()) ** 2).sum())
for test in ['1_H1xS1', '2_H1xS2', '4_H3xS3', '5_H3xS2', '6_H4xS3', '7_H4xS2']:
    tt = T[T.test == test]; hold = tt.holdout.iloc[0]; train = set(json.load(open(f'{B}/splits/v3/{hold}.json'))['train'])
    M = []
    for f in [f'{B}/baselines/manifests_v3/{test}.txt'] + sorted(glob.glob(f'{B}/models/manifests/{test}__*.txt')):
        M += [l.strip().split('|') for l in open(f) if l.strip()]
    M = pd.DataFrame(M, columns=['tag', 'target', 'source'])
    for r in tt.itertuples():
        k, t = r.ko, int(r.hpf); src = PB(r.source)
        others = [c for c in train if c.endswith(f'@{t}') and not c.startswith('control@') and c.split('@')[0] != k]
        avgs = {}
        if others: avgs['avg_other'] = np.mean([PB(c) for c in others], 0) - src
        if f'control@{t}' in train:
            avgs['avg_ctrl'] = PB(f'control@{t}') - src
            pl = sorted(set(np.array([e.split('_')[2] for e in a.obs['Oligo'].astype(str).values[ZC.rows_of(r.target)]])))
            avgs['avg_ctrl_plate'] = PB(f'control@{t}~' + '+'.join(pl)) - src   # plate-matched control trajectory (removes the plate shift); falls back to pooled per zscape_common
            if others:   # average PERTURBED trajectory without plate shift: own-plate control trajectory + mean of (k' - k''s own-plate control) at t
                def _pm(c):
                    pls = sorted(set(np.array([e.split('_')[2] for e in a.obs['Oligo'].astype(str).values[ZC.rows_of(c)]])))
                    return PB(c) - PB(f'control@{t}~' + '+'.join(pls))
                avgs['avg_other_plate'] = avgs['avg_ctrl_plate'] + np.mean([_pm(c) for c in others], 0)
        if not avgs: undefined.append((test, r.target, r.source)); continue
        tA, tB, tF = PB(r.target + '#A'), PB(r.target + '#B'), PB(r.target)
        expr = (tF >= 0.1) | (src >= 0.1)
        preds = {}
        for x in M[(M.target.str.split('#').str[0] == r.target) & (M.source == r.source)].itertuples():
            meth = x.tag.split('_', 3)[3]; base = meth.rsplit('_d', 1)[0] if meth.split('_')[-1].startswith('d') and meth.split('_')[-1][1:].isdigit() else meth
            if base == 'ceiling': continue
            preds.setdefault(base, []).append(np.load(f'{B}/predictions_v3/pred_{x.tag}_{x.target}_unknown.npy').mean(0).astype(np.float64))
        preds = {m: np.mean(v, 0) for m, v in preds.items()}                # baselines: mean of the 3 draws' pseudobulks
        for an, av in avgs.items():
            mA, mB, mF = tA - src - av, tB - src - av, tF - src - av
            top = np.argsort(-np.abs(mA))[:50]
            cand = dict(preds); cand['avg_trajectory'] = src + av; cand['ceiling'] = tA
            for m, p in cand.items():
                d = p - src - av
                rows.append(dict(test=test, target=r.target, source=r.source, avg=an, method=m, n_other=len(others),
                                 top50_r=r_(d[top], mB[top]), top50_r2=r2_(d[top], mB[top]), allgene_r=r_(d[expr], mF[expr]),
                                 top50_slope=float(np.cov(d[top], mB[top])[0, 1] / np.var(mB[top], ddof=1)) if np.var(mB[top]) > 0 else np.nan,   # regression of predicted on measured deviation
                                 top50_norm_ratio=float(np.linalg.norm(d[top]) / np.linalg.norm(mB[top]))))
D = pd.DataFrame(rows); D.to_csv(f'{B}/scores_v3/traj_dev.csv', index=False)
S = D.groupby(['test', 'avg', 'method'])[['top50_r', 'top50_r2', 'allgene_r']].mean().round(3).join(D.groupby(['test', 'avg', 'method'])[['top50_slope', 'top50_norm_ratio']].median().round(3)).join(D.groupby(['test', 'avg', 'method']).size().rename('n'))
S.to_csv(f'{B}/scores_v3/traj_dev_summary.csv')
pd.set_option('display.width', 200); pd.set_option('display.max_rows', 300); print(S.to_string())
print('undefined (no training condition at t):', pd.Series([u[0] for u in undefined]).value_counts().to_dict())
print('TRAJ_DEV_DONE')
