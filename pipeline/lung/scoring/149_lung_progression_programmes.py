"""Step 8 of methods/6_02_lung_change_accuracy_composition_states.md: predicted against real change along fixed programmes of LUAD progression.

Programmes are built from the training patients only: progression = unit axis from the mean epithelial AAH spot to the mean
epithelial LUAD spot, score = projection after centring on the mean of 60,000 training spots (seed 0); three marker scores
(malignancy, proliferation, stromal) = mean of z-scored genes. Per held-out patient and model, against the real paired LUAD spots:
the advance of the mean score, the advance per source cell type (at least 200 spots), and the Pearson r between the smoothed
predicted and real change. Models: Devo spatial, Devo no spatial, the ridge regression, the cell-type mean (key
`Mean_per-transition_x_ct0` of the full dump of step 6 of methods/6_01_*.md) and the copy of the source.

Input   $DEVO_PAPER_WORK/lung/datasets/lung_moscot_npy/; results/lung_visium_s100_dyn10k_{nbrmean,nospat}/preds_dump.npz (step 6 of methods/6_01_*.md)
Output  $DEVO_PAPER_WORK/lung/results/lung_progression/{advance.csv, group_advance.csv, spatial_change.csv, progression_axis.npy}
"""
import os, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "code"))
from common.paths import DATA as _DATA, WORK as _WORK
WORK = str(_WORK / "lung")   # run directory of the lung chain: datasets/, results/, tables/, <run>/
import os, json, warnings
for v in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ.setdefault(v, '8')
os.environ.setdefault('NUMPY_MADVISE_HUGEPAGE', '0')
warnings.filterwarnings('ignore')
os.chdir(WORK)
import numpy as np, pandas as pd
from scipy.stats import wilcoxon
from sklearn.linear_model import Ridge
from sklearn.neighbors import NearestNeighbors

R = os.path.join(WORK, 'datasets/lung_moscot_npy'); OUT = 'results/lung_progression'; os.makedirs(OUT, exist_ok=True)
MIN = 200
meta = json.load(open(f'{R}/meta.json')); ORD = meta['stages']; CTS = meta['celltypes']; GENES = meta['genes']; NS = len(ORD)
gi = {g: i for i, g in enumerate(GENES)}
X = np.load(f'{R}/X.npy', mmap_mode='r'); NB = np.load(f'{R}/nbr_idx.npy', mmap_mode='r'); XY = np.load(f'{R}/xy.npy', mmap_mode='r')
M = pd.read_parquet(f'{R}/meta.parquet'); si = M.si.values; ct_all = M.celltype.map({c: i for i, c in enumerate(CTS)}).values
tr = {k: np.load(f'{R}/train_{k}.npy') for k in ['i0', 'i1', 's0', 's1']}
te = {k: np.load(f'{R}/test_{k}.npy') for k in ['i0', 'i1', 's0', 's1', 'ct0', 'ct1']}
trainp = np.isin(M.patient.values, meta['train_patients'])
ld = lambda p: np.load(p, allow_pickle=True)
zs = ld('results/lung_visium_s100_dyn10k_nbrmean/preds_dump.npz'); zn = ld('results/lung_visium_s100_dyn10k_nospat/preds_dump.npz')
src, gt, trans = zs['src'], zs['gt'], zs['trans']
oh = lambda s: np.eye(NS, dtype=np.float32)[s]
nbm = lambda i: np.asarray(X[np.asarray(NB[i])]).mean(1).astype(np.float32)
P = {'DEVO spatial': zs['DEVO_lung15_latent_dyn_nbrmean_c10k'], 'DEVO no-spatial': zn['DEVO_lung15_latent_dyn_nosp_c10k'],
     'Cell-type mean': zs['Mean_per-transition_x_ct0'], 'Copy source': src}
P['LR'] = Ridge(alpha=10.0).fit(np.hstack([np.asarray(X[tr['i0']]), nbm(tr['i0']), oh(tr['s0']), oh(tr['s1'])]),
                                np.asarray(X[tr['i1']])).predict(np.hstack([src, nbm(te['i0']), oh(te['s0']), oh(te['s1'])])).astype(np.float32)
MODELS = ['Copy source', 'Cell-type mean', 'LR', 'DEVO no-spatial', 'DEVO spatial']

# ── programmes, training patients only ──────────────────────────────────────
rs = np.random.RandomState(0); tsamp = np.sort(rs.choice(np.where(trainp)[0], 60000, replace=False))
Xt = np.asarray(X[tsamp]); mu, sd = Xt.mean(0), Xt.std(0) + 1e-6
EP = CTS.index('Epithelial')
axis = (np.asarray(X[np.where(trainp & (ct_all == EP) & (si == ORD.index('LUAD')))[0]]).mean(0)
        - np.asarray(X[np.where(trainp & (ct_all == EP) & (si == ORD.index('AAH')))[0]]).mean(0)); axis /= np.linalg.norm(axis)
SETS = {'malignancy': ['NAPSA', 'KRT8', 'CEACAM5', 'S100P', 'TFF3'], 'proliferation': ['MKI67', 'TOP2A', 'CCNB1', 'TPX2', 'TYMS'],
        'stromal': ['COL1A1', 'COL1A2', 'COL3A1', 'POSTN', 'MMP2', 'TGFBI']}
def score(A, prog):
    if prog == 'progression': return (A - mu) @ axis
    g = [gi[x] for x in SETS[prog]]; return ((A[:, g] - mu[g]) / sd[g]).mean(1)
PROG = ['progression'] + list(SETS)
scale = {p: score(Xt, p).std() for p in PROG}                             # report in training-spot SD units
print('top axis genes (+):', [GENES[i] for i in np.argsort(-axis)[:12]], '\n             (-):', [GENES[i] for i in np.argsort(axis)[:8]])

adv, grp, spa = [], [], []
for t, pt in [('AAH->LUAD', 'P1'), ('AIS->LUAD', 'P3'), ('MIA->LUAD', 'P10')]:
    m = trans == t; c0 = te['ct0'][m]
    _, nn = NearestNeighbors(n_neighbors=15).fit(XY[te['i0'][m]]).kneighbors(XY[te['i0'][m]]); sm = lambda v: v[nn].mean(1)
    for p in PROG:
        s0 = score(src[m], p) / scale[p]; s1 = score(gt[m], p) / scale[p]
        for k in MODELS:
            sp = score(P[k][m], p) / scale[p]
            adv.append(dict(patient=pt, programme=p, model=k, real=(s1 - s0).mean(), pred=(sp - s0).mean()))
            for c in np.unique(c0):
                if (c0 == c).sum() >= MIN:
                    grp.append(dict(patient=pt, programme=p, model=k, source=CTS[c], real=(s1 - s0)[c0 == c].mean(), pred=(sp - s0)[c0 == c].mean()))
            if k != 'Copy source':
                spa.append(dict(patient=pt, programme=p, model=k, spatial_r=np.corrcoef(sm(sp - s0), sm(s1 - s0))[0, 1],
                                spot_r=np.corrcoef(sp - s0, s1 - s0)[0, 1]))
A = pd.DataFrame(adv); Gp = pd.DataFrame(grp); Sp = pd.DataFrame(spa)
for f, d in [('advance', A), ('group_advance', Gp), ('spatial_change', Sp)]: d.to_csv(f'{OUT}/{f}.csv', index=False)
np.save(f'{OUT}/progression_axis.npy', axis)

pd.set_option('display.width', 250)
print('\n== patient-level advance (SD units): real | predicted per model')
w = A.pivot_table(index=['patient', 'programme'], columns='model', values='pred')[MODELS]; w.insert(0, 'REAL', A.groupby(['patient', 'programme']).real.first())
print(w.round(2).to_string())
print('\n== group advance (patient x source type x programme): r with real, mean |error|; DEVO spatial vs others on |error|')
Gp['err'] = (Gp.pred - Gp.real).abs(); e = Gp.pivot_table(index=['patient', 'programme', 'source'], columns='model', values='err')
for k in MODELS:
    g = Gp[Gp.model == k]; print(f'  {k:16s} r={np.corrcoef(g.pred, g.real)[0, 1]:.2f}  |err|={g.err.mean():.3f}', end='')
    if k != 'DEVO spatial':
        d = e['DEVO spatial'] - e[k]; print(f'   DEVO-sp better {(d < 0).sum()}/{len(d)}, p={wilcoxon(d).pvalue:.2g}', end='')
    print()
for p in PROG:
    g = Gp[Gp.programme == p]; print(f'  {p:13s}', {k: round(np.corrcoef(g[g.model == k].pred, g[g.model == k].real)[0, 1], 2) for k in MODELS[1:]})
print('\n== spatial r of predicted vs real change (15-NN smoothed), and per-spot r')
print(Sp.pivot_table(index=['patient', 'programme'], columns='model', values='spatial_r')[MODELS[1:]].round(2).to_string())
print(Sp.groupby('model')[['spatial_r', 'spot_r']].mean().round(2).to_string())
s = Sp.pivot_table(index=['patient', 'programme'], columns='model', values='spatial_r')
for b in ['LR', 'DEVO no-spatial', 'Cell-type mean']:
    d = s['DEVO spatial'] - s[b]; print(f'  spatial r, DEVO-sp - {b}: {d.mean():+.2f}, better {(d > 0).sum()}/{len(d)}')
