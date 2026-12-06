"""Step 4 of methods/6_02_lung_change_accuracy_composition_states.md: predicted cell-type composition of LUAD per held-out patient (Figure 6D).

Every predicted spot of P1 and P3 is labelled by the k = 15 classifier fitted on at most 60,000 LUAD spots of the training patients
(seed 0). The real composition is that of the labels of the paired LUAD spots. Categories: real labels with at least 200 spots in
the patient, the rest pooled as Other. Distance = Jensen-Shannon divergence (base 2) between predicted and real composition, with a
95% interval from 1,000 bootstrap resamples of spots (seeds 0 to 999, the same resample for every model). Linear sc = fit per cell
type. The source composition and the real target expression through the same classifier are also written.

Input   $DEVO_PAPER_WORK/lung/datasets/lung_moscot_npy/; results/lung_visium_s100_dyn10k_{nbrmean,nospat}/preds_dump.npz (step 6 of methods/6_01_*.md)
Output  $DEVO_PAPER_WORK/lung/tables/lung/{k_patient_composition.csv, k_patient_composition_jsd.csv}   -> source_data/lung/
"""
import os, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "code"))
from common.paths import DATA as _DATA, WORK as _WORK
WORK = str(_WORK / "lung")   # run directory of the lung chain: datasets/, results/, tables/, <run>/
import os, sys, json, warnings
for v in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS'): os.environ.setdefault(v, '8')
os.environ.setdefault('NUMPY_MADVISE_HUGEPAGE', '0'); warnings.filterwarnings('ignore')
os.chdir(WORK)
import numpy as np, pandas as pd
from scipy.spatial.distance import jensenshannon
from sklearn.neighbors import KNeighborsClassifier
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import linsc_lung
R = os.path.join(WORK, 'datasets/lung_moscot_npy'); OUT = 'tables/lung'
meta = json.load(open(f'{R}/meta.json')); ORD = meta['stages']; CTS = meta['celltypes']
X = np.load(f'{R}/X.npy', mmap_mode='r'); M = pd.read_parquet(f'{R}/meta.parquet'); ct_all = M.celltype.map({c: i for i, c in enumerate(CTS)}).values
tr = {k: np.load(f'{R}/train_{k}.npy') for k in ['i1', 's1']}; te = {k: np.load(f'{R}/test_{k}.npy') for k in ['ct0', 'ct1']}
ld = lambda p: np.load(p, allow_pickle=True)
zs = ld('results/lung_visium_s100_dyn10k_nbrmean/preds_dump.npz'); zn = ld('results/lung_visium_s100_dyn10k_nospat/preds_dump.npz')
src, gt, trans = zs['src'], zs['gt'], zs['trans']
P = {'DEVO spatial': zs['DEVO_lung15_latent_dyn_nbrmean_c10k'], 'DEVO no-spatial': zn['DEVO_lung15_latent_dyn_nosp_c10k'],
     'Linear sc': linsc_lung.load()['per cell type'], 'Copy source': src, 'Real expression': gt}
luad = ORD.index('LUAD'); ref = np.unique(tr['i1'][tr['s1'] == luad]); ref = np.sort(np.random.RandomState(0).choice(ref, min(len(ref), 60000), replace=False))
K15 = KNeighborsClassifier(n_neighbors=15, n_jobs=16).fit(np.asarray(X[ref]), ct_all[ref])
comp, jsd = [], []
for t, pt in {'AAH->LUAD': 'P1', 'AIS->LUAD': 'P3'}.items():
    m = trans == t; c0 = te['ct0'][m]; c1 = te['ct1'][m]; tg = [c for c in range(len(CTS)) if (c1 == c).sum() >= 200]; cols = tg + [-1]
    names = [CTS[c] if c >= 0 else 'Other' for c in cols]
    cat = lambda l: np.where(np.isin(l, tg), l, -1); oh = lambda l: (cat(l)[:, None] == np.array(cols)[None]).astype(np.float32)
    S = {'Real LUAD': oh(c1), 'Source': oh(c0)}; S.update({k: oh(K15.predict(v[m])) for k, v in P.items()})
    for k, A in S.items(): comp += [dict(patient=pt, transition=t, set=k, celltype=n, fraction=f) for n, f in zip(names, A.mean(0))]
    B = [np.arange(m.sum())] + [np.random.RandomState(b).randint(0, m.sum(), m.sum()) for b in range(1000)]
    J = {k: np.array([jensenshannon(S[k][i].mean(0), S['Real LUAD'][i].mean(0), base=2) ** 2 for i in B]) for k in S if k != 'Real LUAD'}
    for k, j in J.items():
        jsd.append(dict(patient=pt, transition=t, set=k, n_spots=int(m.sum()), jsd=j[0], ci_lo=np.percentile(j[1:], 2.5), ci_hi=np.percentile(j[1:], 97.5),
                        devo_spatial_closer_frac=np.nan if k == 'DEVO spatial' else float((J['DEVO spatial'][1:] < j[1:]).mean())))
C = pd.DataFrame(comp); C.to_csv(f'{OUT}/k_patient_composition.csv', index=False)
Jd = pd.DataFrame(jsd); Jd.to_csv(f'{OUT}/k_patient_composition_jsd.csv', index=False)
pd.set_option('display.width', 250); print(Jd.round(3).to_string(index=False))
print(C.pivot_table(index=['patient', 'set'], columns='celltype', values='fraction').round(3).to_string())
