"""Step 1 of methods/6_01_lung_dataset_pairs_training_prediction.md: base store of the Visium lung progression data (1,500 highly variable genes).

Reads one AnnData with the raw counts of all sections and one AnnData with the TACCO deconvolution of every spot. The cell type of
a spot is the argmax of the TACCO proportions. Spots of the stage `Normal` are dropped (one patient). The 1,500 highly variable
genes are selected on the counts (scanpy, flavor seurat_v3); the counts are normalised to 10,000 per spot and log1p-transformed.
For every spot the 6 nearest spots of the same section are stored as indices. The script also writes pair tables in which the
target is a random spot of the same cell type at a later stage of the same patient (seed 0); of these, only the test pairs are
carried on (as `test_rand_*` in step 4 of methods/6_01_*.md) and no table of the paper uses them.

Input   $DEVO_PAPER_DATA/lung/lung_progress.h5ad, $DEVO_PAPER_DATA/lung/lung_visium_tacco.h5ad   (these two files were
        made from GEO GSE307534 by a preprocessing that is not in this repository; see methods/6_00_data_and_software.md)
Output  $DEVO_PAPER_WORK/lung/datasets/lung_npy/{X.npy, xy.npy, nbr_idx.npy, meta.parquet, meta.json, {train,test}_{i0,i1,s0,s1,ct0,ct1}.npy}
"""
import os, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "code"))
from common.paths import DATA as _DATA, WORK as _WORK
WORK = str(_WORK / "lung")   # run directory of the lung chain: datasets/, results/, tables/, <run>/
import os
for _v in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ.setdefault(_v, '8')
import json, time, warnings
import numpy as np, pandas as pd, scipy.sparse as sp
import anndata as ad, scanpy as sc
from sklearn.neighbors import kneighbors_graph
warnings.filterwarnings('ignore')

os.makedirs(WORK, exist_ok=True); os.chdir(WORK)
P = str(_DATA / 'lung')
OUT = os.environ.get('DEVO_LU_OUT', f'{WORK}/datasets/lung_npy')
K_NBR = int(os.environ.get('DEVO_LU_NBR_K', '6'))
N_HVG = int(os.environ.get('DEVO_LU_HVG', '1500'))
MIN_CT = int(os.environ.get('DEVO_LU_MIN_CT', '20'))
TEST = os.environ.get('DEVO_LU_TEST', 'P1,P3,P10').split(',')
os.makedirs(OUT, exist_ok=True)
t0 = time.time(); log = lambda m: print(f"[{time.time()-t0:6.0f}s] {m}", flush=True)
ORD = ['AAH', 'AIS', 'MIA', 'LUAD']; SIDX = {s: i for i, s in enumerate(ORD)}
rng = np.random.RandomState(0)

log("loading lung_progress (raw counts)")
a = ad.read_h5ad(f'{P}/lung_progress.h5ad')
b = ad.read_h5ad(f'{P}/lung_visium_tacco.h5ad', backed='r')
dec = [c for c in b.obs.columns if c not in ['patient', 'sample_id', 'stage', 'sample']]
common = a.obs_names.intersection(b.obs_names)
a = a[common].copy()
a.obs['celltype'] = [dec[i] for i in b[common].obs[dec].values.argmax(1)]
a.obs['stage'] = a.obs['stage'].astype(str)
a = a[a.obs.stage.isin(ORD)].copy()
a.obs['si'] = a.obs.stage.map(SIDX)
log(f"  {a.shape} after dropping Normal")

log(f"normalising -> {N_HVG} HVG")
sc.pp.highly_variable_genes(a, n_top_genes=N_HVG, flavor='seurat_v3')
sc.pp.normalize_total(a, target_sum=1e4); sc.pp.log1p(a)
a = a[:, a.var.highly_variable].copy()
X = (a.X.toarray() if sp.issparse(a.X) else np.asarray(a.X)).astype(np.float32)
G = X.shape[1]; genes = list(a.var_names)
M = a.obs[['patient', 'sample_id', 'stage', 'si', 'celltype']].rename(
    columns={'sample_id': 'sample'}).reset_index(drop=True)
XY = np.asarray(a.obsm['spatial'], dtype=np.float64)
del a
log(f"  X={X.shape}  spatial_dim would be k{K_NBR}x{G}={K_NBR*G}")

log("neighbour INDICES (k nearest within each sample)")
nbr_idx = np.full((len(M), K_NBR), -1, np.int32)
for s in M['sample'].unique():
    idx = np.where((M['sample'] == s).values)[0]
    if len(idx) <= K_NBR + 1: continue
    A = kneighbors_graph(XY[idx], n_neighbors=K_NBR, mode='distance', include_self=False).tolil()
    for row, i in enumerate(idx):
        nb = np.asarray(A.rows[row]); dd = np.asarray(A.data[row])
        if len(nb) == 0: continue
        o = np.argsort(dd)[:K_NBR]
        nbr_idx[i, :len(o)] = idx[nb[o]]
nbr_idx[nbr_idx < 0] = 0                     # pad -> self-ish; slot masked by zeros anyway
log(f"  nbr_idx {nbr_idx.shape} ({nbr_idx.nbytes/2**20:.0f} MB)")

cts = sorted(M.celltype.unique()); ct2i = {c: i for i, c in enumerate(cts)}
ct_code = M.celltype.map(ct2i).values.astype(np.int16)


def make_pairs(patients, tag):
    rows = []
    for p in patients:
        mp = (M.patient == p).values
        st = sorted({s for s in M.si.values[mp] if ((M.si.values == s) & mp).sum() >= 100})
        if len(st) < 2:
            log(f"  {tag} {p}: {[ORD[s] for s in st]} -> no transition"); continue
        for x, y in [(u, v) for u in st for v in st if v > u]:   # strictly forward
            si_ = np.where(mp & (M.si.values == x))[0]
            ti_ = np.where(mp & (M.si.values == y))[0]
            n0 = len(rows)
            sc_, tc_ = ct_code[si_], ct_code[ti_]
            for c in sorted(set(sc_) & set(tc_)):
                sm = si_[sc_ == c]; tm = ti_[tc_ == c]
                if len(sm) < MIN_CT or len(tm) < MIN_CT: continue
                pick = tm[rng.randint(0, len(tm), size=len(sm))]
                rows.extend(zip(sm, pick, [x] * len(sm), [y] * len(sm)))
            log(f"  {tag} {p}: {ORD[x]}->{ORD[y]} {len(rows)-n0:,} pairs")
    d = np.asarray(rows, dtype=np.int64)
    return d


allp = sorted(M.patient.unique())
test_p = [p for p in TEST if p in allp]; train_p = [p for p in allp if p not in test_p]
log(f"train {len(train_p)} patients, test {test_p}")
TR = make_pairs(train_p, 'TRAIN'); TE = make_pairs(test_p, 'TEST')
log(f"train={len(TR):,}  test={len(TE):,}")

np.save(f'{OUT}/X.npy', X)
np.save(f'{OUT}/nbr_idx.npy', nbr_idx)
for tag, d in [('train', TR), ('test', TE)]:
    np.save(f'{OUT}/{tag}_i0.npy', d[:, 0].astype(np.int32))
    np.save(f'{OUT}/{tag}_i1.npy', d[:, 1].astype(np.int32))
    np.save(f'{OUT}/{tag}_s0.npy', d[:, 2].astype(np.int8))
    np.save(f'{OUT}/{tag}_s1.npy', d[:, 3].astype(np.int8))
    np.save(f'{OUT}/{tag}_ct0.npy', ct_code[d[:, 0]])
    np.save(f'{OUT}/{tag}_ct1.npy', ct_code[d[:, 1]])
M.to_parquet(f'{OUT}/meta.parquet'); np.save(f'{OUT}/xy.npy', XY.astype(np.float32))
json.dump({'gene_size': G, 'n_hvg': N_HVG, 'k_nbr': K_NBR,
           'spatial_dim': K_NBR * G,
           'spatial_meaning': f'{K_NBR} neighbour spots x {G} genes, gathered from X via nbr_idx',
           'format': 'compact-npy (index based; no zarr, no materialised spatial)',
           'n_train': int(len(TR)), 'n_test': int(len(TE)),
           'train_patients': train_p, 'test_patients': test_p,
           'stages': ORD, 'celltypes': cts, 'genes': genes,
           'dropped': 'Normal (single patient P4)',
           'pairing': 'lineage-constrained random, strictly forward stage'},
          open(f'{OUT}/meta.json', 'w'), indent=2)

tot = sum(os.path.getsize(f'{OUT}/{f}') for f in os.listdir(OUT) if f.endswith('.npy'))
print(f"\n=== SUMMARY ===", flush=True)
print(f"  genes {G}  k={K_NBR}  spatial_dim={K_NBR*G}", flush=True)
print(f"  train {len(TR):,} pairs   test {len(TE):,} pairs", flush=True)
print(f"  TOTAL ON DISK: {tot/2**30:.2f} GB   (materialised zarr equivalent ~{(len(TR)+len(TE))*2*(G+K_NBR*G)*4/2**30:.0f} GB)", flush=True)
print(f"=== DONE -> {OUT} ===", flush=True)
