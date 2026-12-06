"""Step 2 of methods/6_02_lung_change_accuracy_composition_states.md: cell-type assignment of the predicted spots (read by step 3 of methods/6_02_*.md).

Every prediction is labelled by a k-nearest-neighbour classifier (k = 15) fitted on at most 60,000 LUAD spots of the training
patients (seed 0, TACCO labels) and compared with the label of the paired real target spot: macro, micro and weighted F1 over cell
types with at least 200 real target spots. Also written: the change of every cell-type proportion per patient.
Models as in step 1 of methods/6_02_*.md (same DEVO_PROT_MODELS and DEVO_PROT_OUT), plus the copy of the source and the real target expression.

Input   $DEVO_PAPER_WORK/lung/datasets/lung_moscot_npy/, results/lung_visium_s100_dyn10k_{nbrmean,nospat}/preds_dump.npz (step 6 of methods/6_01_*.md)
Output  $DEVO_PAPER_WORK/lung/results/lung_protocol_benchmark/dyn10k/{celltype_knn_f1.csv, composition_detail_<patient>.csv}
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
os.makedirs(WORK, exist_ok=True); os.chdir(WORK)
import numpy as np, pandas as pd
from sklearn.linear_model import Ridge
from sklearn.metrics import f1_score
from sklearn.neighbors import KNeighborsClassifier

R = f'{WORK}/datasets/lung_moscot_npy'
MIN = int(os.environ.get('DEVO_PROT_MIN', '200'))
OUT = os.environ.get('DEVO_PROT_OUT', 'results/lung_protocol_benchmark'); os.makedirs(OUT, exist_ok=True)
meta = json.load(open(f'{R}/meta.json')); ORD = meta['stages']; CTS = meta['celltypes']; NS = len(ORD)
X = np.load(f'{R}/X.npy', mmap_mode='r'); NB = np.load(f'{R}/nbr_idx.npy', mmap_mode='r')
M = pd.read_parquet(f'{R}/meta.parquet'); si = M.si.values; ct_all = M.celltype.map({c: i for i, c in enumerate(CTS)}).values
tr = {k: np.load(f'{R}/train_{k}.npy') for k in ['i0', 'i1', 's0', 's1']}
te = {k: np.load(f'{R}/test_{k}.npy') for k in ['i0', 'i1', 's0', 's1', 'ct0', 'ct1']}
PAT = {'AAH->LUAD': 'P1', 'AIS->LUAD': 'P3', 'MIA->LUAD': 'P10'}
ld = lambda p: np.load(p, allow_pickle=True)
specs = [s.split('=') for s in os.environ['DEVO_PROT_MODELS'].split(',')]
z0 = ld(f'results/lung_visium_s100_{specs[0][1].split(":")[0]}/preds_dump.npz')
src, gt, trans = z0['src'], z0['gt'], z0['trans']
preds = {}
for label, dk in specs:
    d, k = dk.split(':'); z = ld(f'results/lung_visium_s100_{d}/preds_dump.npz')
    assert np.array_equal(z['gt'], gt); preds[label] = z[k]
oh = lambda s: np.eye(NS, dtype=np.float32)[s]
nbm = lambda i: np.asarray(X[np.asarray(NB[i])]).mean(1).astype(np.float32)
preds['LR'] = Ridge(alpha=10.0).fit(np.hstack([np.asarray(X[tr['i0']]), nbm(tr['i0']), oh(tr['s0']), oh(tr['s1'])]),
                                    np.asarray(X[tr['i1']])).predict(np.hstack([src, nbm(te['i0']), oh(te['s0']), oh(te['s1'])])).astype(np.float32)
mct = np.zeros_like(src)
for t in PAT:
    m = trans == t; idx = np.where(m)[0]
    for c in np.unique(te['ct0'][m]):
        cm = te['ct0'][m] == c; mct[idx[cm]] = src[m][cm].mean(0)
preds['Mean (ct)'] = mct
preds['Copy source'] = src.copy(); preds['GT expression (ceiling)'] = gt.copy()
NAMES = list(preds)

# ── (1) kNN cell-type assignment F1 ─────────────────────────────────────────
luad = ORD.index('LUAD')
ref = np.unique(tr['i1'][tr['s1'] == luad])                                # training patients' LUAD spots
ref = np.random.RandomState(0).choice(ref, min(len(ref), 60000), replace=False)
knn = KNeighborsClassifier(n_neighbors=15, n_jobs=16).fit(np.asarray(X[np.sort(ref)]), ct_all[np.sort(ref)])
rows = []
for t in PAT:
    m = trans == t; y = te['ct1'][m]
    keep = [c for c in range(len(CTS)) if (y == c).sum() >= MIN]
    for nm in NAMES:
        p = knn.predict(preds[nm][m])
        rows.append(dict(patient=PAT[t], model=nm, n_celltypes=len(keep),
                         macro_f1=f1_score(y, p, labels=keep, average='macro', zero_division=0),
                         micro_f1=f1_score(y, p, labels=keep, average='micro', zero_division=0),
                         weighted_f1=f1_score(y, p, labels=keep, average='weighted', zero_division=0)))
F = pd.DataFrame(rows); F.to_csv(f'{OUT}/celltype_knn_f1.csv', index=False)
pd.set_option('display.width', 220)
print(f"== cell-type kNN assignment F1 vs the real paired target label (celltypes with >= {MIN} target spots)")
print(F.pivot(index='model', columns='patient', values=['macro_f1', 'micro_f1', 'weighted_f1']).loc[NAMES].round(3).to_string())

# ── (2) composition detail ─────────────────────────────────────────────────
print(f"\n== composition: change in celltype proportion, source -> target (celltypes with >= {MIN} source spots)")
SHOW = [n for n in NAMES if n not in ('Copy source', 'GT expression (ceiling)', 'Mean (ct)')]
for t in PAT:
    a = ORD.index(t.split('->')[0]); m = trans == t; i1 = te['i1'][m]
    _, fo = np.unique(i1, return_index=True); fo = np.sort(fo)
    pat = M.patient.values[i1[fo[0]]]; rf = np.where((M.patient == pat).values & (si == a))[0]
    k1 = KNeighborsClassifier(n_neighbors=1, n_jobs=8).fit(np.asarray(X[rf]), ct_all[rf])
    pr = lambda l: np.bincount(l, minlength=len(CTS)) / len(l)
    s0 = pr(k1.predict(src[m])); keepc = np.where(np.bincount(te['ct0'][m], minlength=len(CTS)) >= MIN)[0]
    D = pd.DataFrame({'celltype': [CTS[c] for c in keepc], 'source prop': s0[keepc],
                      'REAL change': (pr(k1.predict(gt[m][fo])) - s0)[keepc]})
    for nm in SHOW:
        D[nm] = (pr(k1.predict(preds[nm][m][fo])) - s0)[keepc]
    print(f"\n-- {PAT[t]} ({t})"); print(D.round(3).to_string(index=False))
    D.to_csv(f'{OUT}/composition_detail_{PAT[t]}.csv', index=False)
