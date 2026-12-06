"""Step 1 of methods/6_02_lung_change_accuracy_composition_states.md: scores of the lung predictions under one fixed protocol (Figure 6B and C).

Transitions AAH->LUAD (patient P1) and AIS->LUAD (P3); a cell type enters a metric only with at least 200 spots. Differentially
expressed genes of a transition: |standardised mean difference| >= 0.25 between the two stages on spots of the training patients
(per cell type for the per-cell-type score). pop_dpcc = Pearson r over these genes between the real and the predicted mean change
of all spots; ct_dpcc = the same per source cell type (at least 5 genes). Also written (not used by the figures): the
composition-shift table and the neighbour co-occurrence table. Models: the prediction dumps named in DEVO_PROT_MODELS
(label=folder:key), a ridge regression fitted here (alpha 10, on [source, mean of the 6 neighbours, one-hot source and target
stage]) and the mean of the source cell type.

Settings of the paper: DEVO_PROT_OUT=results/lung_protocol_benchmark/dyn10k and
DEVO_PROT_MODELS="Dyn 10k spatial=dyn10k_nbrmean:DEVO_lung15_latent_dyn_nbrmean_c10k,Dyn 10k no-spatial=dyn10k_nospat:DEVO_lung15_latent_dyn_nosp_c10k"
Input   $DEVO_PAPER_WORK/lung/datasets/lung_moscot_npy/, results/lung_visium_s100_dyn10k_{nbrmean,nospat}/preds_dump.npz (step 6 of methods/6_01_*.md)
Output  $DEVO_PAPER_WORK/lung/results/lung_protocol_benchmark/dyn10k/{pop_dpcc.csv, ct_dpcc.csv, composition.csv, offdiag.csv}
"""
import os, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "code"))
from common.paths import DATA as _DATA, WORK as _WORK
WORK = str(_WORK / "lung")   # run directory of the lung chain: datasets/, results/, tables/, <run>/
import os, sys, json, warnings
for v in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ.setdefault(v, '8')
os.environ.setdefault('NUMPY_MADVISE_HUGEPAGE', '0')
warnings.filterwarnings('ignore')
os.makedirs(WORK, exist_ok=True); os.chdir(WORK)
from collections import Counter
import numpy as np, pandas as pd
from scipy.stats import wilcoxon, pearsonr
from sklearn.linear_model import Ridge
from sklearn.neighbors import KNeighborsClassifier, NearestNeighbors

R = f'{WORK}/datasets/lung_moscot_npy'
MIN = int(os.environ.get('DEVO_PROT_MIN', '200'))
TR = os.environ.get('DEVO_PROT_TRANS', 'AAH->LUAD,AIS->LUAD').split(',')
OUT = os.environ.get('DEVO_PROT_OUT', 'results/lung_protocol_benchmark'); os.makedirs(OUT, exist_ok=True)
meta = json.load(open(f'{R}/meta.json')); ORD = meta['stages']; CTS = meta['celltypes']; NS = len(ORD)
X = np.load(f'{R}/X.npy', mmap_mode='r'); NB = np.load(f'{R}/nbr_idx.npy', mmap_mode='r'); XY = np.load(f'{R}/xy.npy', mmap_mode='r')
M = pd.read_parquet(f'{R}/meta.parquet'); si = M.si.values; ct_all = M.celltype.map({c: i for i, c in enumerate(CTS)}).values
tr = {k: np.load(f'{R}/train_{k}.npy') for k in ['i0', 'i1', 's0', 's1']}
te = {k: np.load(f'{R}/test_{k}.npy') for k in ['i0', 'i1', 's0', 's1', 'ct0', 'ct1']}
tsp = np.zeros(len(M), bool); tsp[tr['i0']] = True; tsp[tr['i1']] = True
PAT = {'AAH->LUAD': 'P1', 'AIS->LUAD': 'P3', 'MIA->LUAD': 'P10'}

ld = lambda p: np.load(p, allow_pickle=True)
specs = [s.split('=') for s in os.environ['DEVO_PROT_MODELS'].split(',')]
z0 = ld(f'results/lung_visium_s100_{specs[0][1].split(":")[0]}/preds_dump.npz')
src, gt, trans = z0['src'], z0['gt'], z0['trans']
preds = {}
for label, dk in specs:
    d, k = dk.split(':'); z = ld(f'results/lung_visium_s100_{d}/preds_dump.npz')
    assert np.array_equal(z['gt'], gt) and np.array_equal(z['trans'], trans), f'{d}: test pairs differ'
    preds[label] = z[k]
oh = lambda s: np.eye(NS, dtype=np.float32)[s]
nbm = lambda i: np.asarray(X[np.asarray(NB[i])]).mean(1).astype(np.float32)
preds['LR'] = Ridge(alpha=10.0).fit(np.hstack([np.asarray(X[tr['i0']]), nbm(tr['i0']), oh(tr['s0']), oh(tr['s1'])]),
                                    np.asarray(X[tr['i1']])).predict(np.hstack([src, nbm(te['i0']), oh(te['s0']), oh(te['s1'])])).astype(np.float32)
mct = np.zeros_like(src)
for t in TR:
    m = trans == t; idx = np.where(m)[0]
    for c in np.unique(te['ct0'][m]):
        cm = te['ct0'][m] == c; mct[idx[cm]] = src[m][cm].mean(0)
preds['Mean (ct)'] = mct
NAMES = list(preds)


def pcc(u, v):
    u = u - u.mean(); v = v - v.mean(); d = np.linalg.norm(u) * np.linalg.norm(v); return float((u * v).sum() / d) if d > 0 else np.nan


def deg(a, b, cmask=None):
    ma = tsp & (si == a); mb = tsp & (si == b)
    if cmask is not None: ma = ma & cmask; mb = mb & cmask
    if ma.sum() < 50 or mb.sum() < 50: return np.array([], int)
    A = np.asarray(X[ma]); B = np.asarray(X[mb]); sd = np.sqrt(.5 * (A.var(0) + B.var(0))) + 1e-8
    return np.where(np.abs(B.mean(0) - A.mean(0)) / sd >= 0.25)[0]


# ── DEG delta PCC ───────────────────────────────────────────────────────────
pop, cell = [], []
for t in TR:
    a, b = [ORD.index(x) for x in t.split('->')]; m = trans == t; dgt = gt[m] - src[m]; g = deg(a, b)
    for nm in NAMES:
        pop.append(dict(model=nm, patient=PAT[t], pcc=pcc(dgt[:, g].mean(0), (preds[nm][m] - src[m])[:, g].mean(0))))
    for ci, c in enumerate(CTS):
        mc = te['ct0'][m] == ci
        if mc.sum() < MIN: continue
        gc = deg(a, b, ct_all == ci)
        if len(gc) < 5: continue
        for nm in NAMES:
            cell.append(dict(model=nm, transition=t, celltype=c, n_spots=int(mc.sum()),
                             pcc=pcc(dgt[mc][:, gc].mean(0), (preds[nm][m] - src[m])[mc][:, gc].mean(0))))
Pp = pd.DataFrame(pop); Cc = pd.DataFrame(cell)
piv = Cc.pivot_table(index=['transition', 'celltype'], columns='model', values='pcc')
print(f"=== protocol: transitions {TR}, min {MIN} spots ===\n\n== population DEG delta PCC")
print(Pp.pivot(index='model', columns='patient', values='pcc').loc[NAMES].round(3).to_string())
print(f"\n== per-celltype DEG delta PCC ({len(piv)} groups)")
REF = [n for n in NAMES if 'spatial' in n.lower() and 'no-sp' not in n.lower() and 'reported' not in n.lower()][:1] or [NAMES[0]]
for nm in NAMES:
    s = f"  {nm:28s} mean={piv[nm].mean():.3f}"
    for ref in REF + ['LR']:
        if nm != ref: s += f" | vs {ref}: {piv[nm].mean() - piv[ref].mean():+.3f}, p={wilcoxon(piv[nm], piv[ref]).pvalue:.2f}"
    print(s)


# ── composition shift ──────────────────────────────────────────────────────
def props(l, k): c = np.bincount(l, minlength=len(CTS)).astype(float); return c / c.sum()


rows, KNN, FO = [], {}, {}
for t in TR:
    a = ORD.index(t.split('->')[0]); m = trans == t; i1 = te['i1'][m]
    _, fo = np.unique(i1, return_index=True); fo = np.sort(fo); FO[t] = fo
    pat = M.patient.values[i1[fo[0]]]; ref = np.where((M.patient == pat).values & (si == a))[0]
    KNN[t] = knn = KNeighborsClassifier(n_neighbors=1, n_jobs=8).fit(np.asarray(X[ref]), ct_all[ref])
    keep = np.where(np.bincount(te['ct0'][m], minlength=len(CTS)) >= MIN)[0]          # celltypes with >= MIN source spots
    s0 = props(knn.predict(src[m]), None); d_gt = props(knn.predict(gt[m][fo]), None) - s0
    for nm in NAMES:
        d = props(knn.predict(preds[nm][m][fo]), None) - s0
        rows.append(dict(patient=PAT[t], model=nm, n_celltypes=len(keep), rmse=np.sqrt(np.mean((d[keep] - d_gt[keep]) ** 2)),
                         pcc=pearsonr(d_gt[keep], d[keep])[0]))
Cs = pd.DataFrame(rows)
print(f"\n== composition-shift (celltypes with >= {MIN} source spots; lower RMSE / higher PCC better)")
print(Cs.pivot(index='model', columns='patient', values=['rmse', 'pcc']).loc[NAMES].round(4).to_string())


# ── off-diagonal co-occurrence concordance ─────────────────────────────────
def edges_of(coords):
    _, ind = NearestNeighbors(n_neighbors=7).fit(coords).kneighbors(coords)
    u = np.repeat(np.arange(len(coords)), 6); v = ind[:, 1:].ravel()
    e = np.unique(np.stack([np.minimum(u, v), np.maximum(u, v)], 1), axis=0); return e[:, 0], e[:, 1]


def log2oe(edges, labels, cats):
    ca = cats + ['Other']; lut = {c: i for i, c in enumerate(ca)}
    L = np.array([lut.get(c, lut['Other']) for c in labels]); K = len(ca); eu, ev = edges
    c = np.bincount(L[eu] * K + L[ev], minlength=K * K).reshape(K, K).astype(float); c = c + c.T
    tot = c.sum(); p = c.sum(1) / (tot + 1e-12); kk = [lut[x] for x in cats]
    return np.array([[np.log2((c[kk[i], kk[j]] / (tot + 1e-12) + 1e-9) / (p[kk[i]] * p[kk[j]] + 1e-9)) for j in range(len(cats))] for i in range(len(cats))])


od = []
for t in TR:
    m = trans == t; fo = FO[t]; idx1 = te['i1'][m][fo]; ed = edges_of(np.asarray(XY[idx1]))
    gl = np.array([CTS[c] for c in te['ct1'][m][fo]]); cnt = Counter(gl)
    cats = sorted([c for c in cnt if cnt[c] >= MIN], key=lambda x: -cnt[x]); iu = np.triu_indices(len(cats), 1)
    y = log2oe(ed, gl, cats)[iu]
    for nm in NAMES:
        x = log2oe(ed, np.array([CTS[c] for c in KNN[t].predict(preds[nm][m][fo])]), cats)[iu]
        od.append(dict(patient=PAT[t], model=nm, n_pairs=len(x), concord=np.mean(np.sign(x) == np.sign(y)) * 100,
                       slope=np.polyfit(x, y, 1)[0] if len(x) > 1 else np.nan, r=pearsonr(x, y)[0] if len(x) > 2 else np.nan))
OD = pd.DataFrame(od)
print(f"\n== off-diagonal log2 O/E vs ground truth (categories: celltypes with >= {MIN} real target spots)")
print(OD.pivot(index='model', columns='patient', values=['concord', 'r']).loc[NAMES].round(2).to_string())
for f, D in [('pop_dpcc', Pp), ('ct_dpcc', Cc), ('composition', Cs), ('offdiag', OD)]:
    D.to_csv(f'{OUT}/{f}.csv', index=False)
print(f"\n=== DONE -> {OUT}")
