"""Step 7 of methods/6_03_lung_maps_pairing_weight_niche_embedding.md: representations of the microenvironment of the held-out source spots (needs a GPU and the
checkpoint of Devo spatial).

The microenvironment input of a source spot is the mean expression of its 6 nearest spots (1,500 genes); the model maps it through
spatial_embed (Linear, SiLU, Linear). Representations of the 24,000 held-out source spots: `learned` = spatial_embed of the trained
model; `random init` = the same architecture at random initialisation (torch seed 0); `raw` = the input itself; `raw PCA-50` = the
input standardised and projected on 50 principal components fitted on 50,000 training spots (seed 0).
With NPROJ_DUMP=<file.npz> the representations, the real source and paired LUAD expression, the transition and the flags of the
differentially expressed genes are saved, and step 8 of methods/6_03_*.md computes the scores on a CPU.

Command  NPROJ_DUMP=intermediate/lung_niche_projection_reps.npz NPROJ_DUMP_ONLY=1 python prep_niche_projection.py
Input    $DEVO_PAPER_WORK/lung/datasets/lung_moscot_npy/, $DEVO_PAPER_WORK/lung/lung15_latent_dyn_nbrmean_c10k/model.pt (step 5 of methods/6_01_*.md),
         results/lung_visium_s100_dyn10k_nbrmean/preds_dump.npz (step 6 of methods/6_01_*.md)
Output   $DEVO_PAPER_WORK/lung/intermediate/lung_niche_projection_reps.npz
"""
import os, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "code"))
from common.paths import DATA as _DATA, WORK as _WORK
WORK = str(_WORK / "lung")   # run directory of the lung chain: datasets/, results/, tables/, <run>/
import os, sys, json, warnings
os.environ.setdefault('CUDA_VISIBLE_DEVICES', os.environ.get('DEVO_GPU', '7'))
for v in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS'): os.environ.setdefault(v, '8')
os.environ.setdefault('NUMPY_MADVISE_HUGEPAGE', '0'); warnings.filterwarnings('ignore')
R = os.path.join(WORK, 'datasets/lung_moscot_npy')
# build of the model of the figure (as lung_3_infer.sh and 39_deg_eval_lung15.py): latent AE, hidden 1024, additive neighbour-mean path
os.environ.update(DEVO_LATENT='ae', DEVO_LATENT_K='100', DEVO_LATENT_REC='1.0', DEVO_LATENT_BASIS=f'{R}/latent_basis_train.npz', DEVO_FM_HIDDEN='1024', DEVO_FM_NBR_MEAN='1')
sys.path.insert(0, os.path.join(os.environ['DEVO_PKG'], 'src'))   # src/ of the Devo package checkout (branch spatial_release): devo/
os.chdir(WORK)
import numpy as np, pandas as pd, torch
from scipy.stats import wilcoxon
from sklearn.decomposition import PCA
from sklearn.neighbors import NearestNeighbors
from devo.script_util import get_default_args
from devo.model import get_models
from devo.helper import dist_util
OUT = 'tables/lung'
meta = json.load(open(f'{R}/meta.json')); ORD = meta['stages']; GENES = meta['genes']; G = len(GENES)
X = np.load(f'{R}/X.npy', mmap_mode='r'); NB = np.load(f'{R}/nbr_idx.npy', mmap_mode='r'); M = pd.read_parquet(f'{R}/meta.parquet'); si = M.si.values
tr = {k: np.load(f'{R}/train_{k}.npy') for k in ['i0', 'i1']}; i0 = np.load(f'{R}/test_i0.npy')
tsp = np.zeros(len(M), bool); tsp[tr['i0']] = True; tsp[tr['i1']] = True
z = np.load('results/lung_visium_s100_dyn10k_nbrmean/preds_dump.npz', allow_pickle=True); src, gt, trans = z['src'], z['gt'], z['trans']
nbm = lambda i: np.asarray(X[np.asarray(NB[i])]).mean(1).astype(np.float32)
raw = nbm(i0)

def build(ck):
    a = get_default_args(); a.update({'batch_size': 1024, 'learn_sigma': True, 'gene_size': G, 'use_embedding': False, 'hidden_sizes': 1024,
                                      'num_heads': 16, 'num_layers': 3, 'model_path': ck, 'tahoe': False, 'llama': False, 'spatial_dim': G,
                                      'non_spatial': False})
    return get_models(a)
dev = torch.device('cuda'); ck = 'lung15_latent_dyn_nbrmean_c10k/model.pt'
net = build(ck).to(dev); miss, _ = net.load_state_dict(dist_util.load_state_dict(ck), strict=False); assert len(miss) == 0, miss[:4]; net.eval()
torch.manual_seed(0); rnd = build(ck).to(dev).eval()                          # same architecture, random initialisation
def emb(m):
    with torch.no_grad(): return np.concatenate([m.spatial_embed(torch.as_tensor(raw[s:s + 4096], device=dev)).cpu().numpy() for s in range(0, len(raw), 4096)]).astype(np.float32)
REP = {'learned': emb(net), 'random init': emb(rnd), 'raw': raw}
trn = np.random.RandomState(0).choice(tr['i0'], 50000, replace=False); Rt = nbm(trn); mu, sd = Rt.mean(0), Rt.std(0) + 1e-6
REP['raw PCA-50'] = PCA(50, random_state=0).fit((Rt - mu) / sd).transform((raw - mu) / sd).astype(np.float32)
print({k: v.shape for k, v in REP.items()}, flush=True)
if os.environ.get('NPROJ_DUMP'):                                              # intermediate: representations + targets, scored on CPU by score_niche_projection.py
    TR = {'AAH->LUAD': 'P1', 'AIS->LUAD': 'P3', 'MIA->LUAD': 'P10'}; isdeg_ = {}
    for t in TR: a_, b_ = [ORD.index(x) for x in t.split('->')]; A_ = np.asarray(X[tsp & (si == a_)]); B_ = np.asarray(X[tsp & (si == b_)]); \
        isdeg_[t] = np.abs(B_.mean(0) - A_.mean(0)) / (np.sqrt(.5 * (A_.var(0) + B_.var(0))) + 1e-8) >= 0.25
    np.savez_compressed(os.environ['NPROJ_DUMP'], learned=REP['learned'], random_init=REP['random init'], raw=REP['raw'], raw_pca50=REP['raw PCA-50'],
                        src=src, gt=gt, trans=trans, genes=np.array(GENES), deg_transitions=np.array(list(TR)), deg=np.stack([isdeg_[t] for t in TR]))
    print('dumped', os.environ['NPROJ_DUMP'], flush=True)
    if os.environ.get('NPROJ_DUMP_ONLY'): sys.exit(0)

def r2(rep, Y):
    _, ind = NearestNeighbors(n_neighbors=31, metric='cosine').fit(rep).kneighbors(rep); loc = Y[ind[:, 1:]].mean(1)
    return 1 - ((Y - loc) ** 2).sum(0) / (((Y - Y.mean(0)) ** 2).sum(0) + 1e-9)
def deg(a, b):
    A_ = np.asarray(X[tsp & (si == a)]); B_ = np.asarray(X[tsp & (si == b)])
    return np.abs(B_.mean(0) - A_.mean(0)) / (np.sqrt(.5 * (A_.var(0) + B_.var(0))) + 1e-8) >= 0.25
rows, summ = [], []
for t, pt in {'AAH->LUAD': 'P1', 'AIS->LUAD': 'P3', 'MIA->LUAD': 'P10'}.items():
    m = trans == t; a, b = [ORD.index(x) for x in t.split('->')]; isdeg = deg(a, b)
    for tgt, Y in [('LUAD expression', gt[m]), ('change (LUAD - source)', gt[m] - src[m])]:
        ok = Y.std(0) > 0; S = {k: r2(v[m], Y) for k, v in REP.items()}
        rows += [dict(patient=pt, target=tgt, gene=GENES[g], deg=bool(isdeg[g]), **{k: S[k][g] for k in REP}) for g in np.where(ok)[0]]
        for gs, sel in [('all genes', ok), ('DEGs', ok & isdeg)]:
            for k in ['raw', 'raw PCA-50', 'random init']:
                d = S['learned'][sel] - S[k][sel]
                summ.append(dict(patient=pt, target=tgt, genes=gs, n_genes=int(sel.sum()), comparison=f'learned vs {k}', mean_learned=S['learned'][sel].mean(),
                                 mean_other=S[k][sel].mean(), wins=int((d > 0).sum()), frac_wins=float((d > 0).mean()), p_wilcoxon=wilcoxon(d).pvalue))
        print(pt, tgt, {k: round(float(S[k][ok].mean()), 4) for k in REP}, flush=True)
pd.DataFrame(rows).to_csv(f'{OUT}/n_niche_projection_pergene.csv', index=False)
Sm = pd.DataFrame(summ); Sm.to_csv(f'{OUT}/n_niche_projection_summary.csv', index=False)
pd.set_option('display.width', 250); print(Sm.round(4).to_string(index=False))
