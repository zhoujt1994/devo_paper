"""Step 8 of methods/6_02_lung_change_accuracy_composition_states.md: progression axis per held-out patient and source cell type (tables i_progression_*).

From 149_lung_progression_programmes.py (same step): the predicted and the real change along the progression axis per (patient, source cell type), P1 and P3 only; Linear sc
(fit per cell type) is added with the stored axis. Pearson r over groups and a paired bootstrap over groups for the difference in r
between Devo spatial and each other model (10,000 resamples, seed 0). The within-patient r is also written.

Input   $DEVO_PAPER_WORK/lung/results/lung_progression/{group_advance.csv, progression_axis.npy} (149_lung_progression_programmes.py);
        results/lung_visium_s100_dyn10k_nbrmean/preds_dump.npz; datasets/lung_moscot_npy/{meta.json, test_ct0.npy}
Output  $DEVO_PAPER_WORK/lung/tables/lung/{i_progression_groups.csv, i_progression_tests.csv}   -> source_data/lung/
"""
import os, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "code"))
from common.paths import DATA as _DATA, WORK as _WORK
WORK = str(_WORK / "lung")   # run directory of the lung chain: datasets/, results/, tables/, <run>/
import os
os.chdir(WORK)
import numpy as np, pandas as pd

IN = 'results/lung_progression'; OUT = 'tables/lung'
G = pd.read_csv(f'{IN}/group_advance.csv'); G = G[(G.programme == 'progression') & G.patient.isin(['P1', 'P3'])].drop(columns='programme')
import json, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import linsc_lung
R_ = os.path.join(WORK, 'datasets/lung_moscot_npy'); CTS = json.load(open(f'{R_}/meta.json'))['celltypes']
z = np.load('results/lung_visium_s100_dyn10k_nbrmean/preds_dump.npz', allow_pickle=True); src, trans = z['src'], z['trans']; ct0 = np.load(f'{R_}/test_ct0.npy')
ax_ = np.load(f'{IN}/progression_axis.npy'); dsc = (linsc_lung.load()['per cell type'] - src) @ ax_      # change along the axis (centring cancels)
Lrow = []
for (pt, s_), g in G[G.model == 'DEVO spatial'].groupby(['patient', 'source']):
    m = (trans == {'P1': 'AAH->LUAD', 'P3': 'AIS->LUAD'}[pt]) & (ct0 == CTS.index(s_)); Lrow.append(dict(patient=pt, model='Linear sc', source=s_, real=g.real.iloc[0], pred=dsc[m].mean()))
chk = G[G.model == 'Copy source'].pred.abs().max(); assert chk < 1e-6
G = pd.concat([G, pd.DataFrame(Lrow)], ignore_index=True)
G.to_csv(f'{OUT}/i_progression_groups.csv', index=False)
W = G.pivot_table(index=['patient', 'source'], columns='model', values='pred'); real = G.groupby(['patient', 'source']).real.first().reindex(W.index).values
r = lambda p, y: np.corrcoef(p, y)[0, 1]
rng = np.random.RandomState(0); B = rng.randint(0, len(W), (10000, len(W))); T = []
for b in ['Linear sc', 'LR', 'DEVO no-spatial', 'Cell-type mean']:
    d = np.array([r(W['DEVO spatial'].values[i], real[i]) - r(W[b].values[i], real[i]) for i in B])
    T.append(dict(a='DEVO spatial', b=b, n=len(W), r_a=r(W['DEVO spatial'], real), r_b=r(W[b], real), diff=r(W['DEVO spatial'], real) - r(W[b], real),
                  ci_lo=np.nanpercentile(d, 2.5), ci_hi=np.nanpercentile(d, 97.5), p_boot=2 * min((d <= 0).mean(), (d >= 0).mean())))
T = pd.DataFrame(T); T.to_csv(f'{OUT}/i_progression_tests.csv', index=False); print(T.round(3).to_string())
C = G.assign(real=G.real - G.groupby(['patient', 'model']).real.transform('mean'), pred=G.pred - G.groupby(['patient', 'model']).pred.transform('mean'))
print('within-patient r:', {k: round(np.corrcoef(g.pred, g.real)[0, 1], 2) for k, g in C.groupby('model')})
print('patient mean change:'); print(G.groupby(['patient', 'model'])[['real', 'pred']].mean().round(2).to_string())
