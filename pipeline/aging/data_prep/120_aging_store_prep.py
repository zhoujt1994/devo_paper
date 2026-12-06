"""Step 1 of methods/5_01_aging_atlas_registration_pairs.md: base store of the MERFISH aging atlas (20 mice, one coronal section each, 300 genes).

The counts of every cell are normalised to 10,000 and log1p-transformed. For every cell the 48 (and 6) nearest cells of the same
section are stored as indices. The conditioning vocabulary is written to meta.json: stage = age in months, label = 'cell type in
subregion' (the label embeddings must exist in the Bio-Medical-Llama-3-8B tables of the Devo package), stage_u = age rescaled to
[0, 1] over 3.4 to 34.5 months. A 30-component PCA fitted on 200,000 cells of the training sections (seed 0) is stored for step 2 of methods/5_01_*.md.
The held-out list written here (46, 80, 86) is replaced in step 4 of methods/5_01_*.md by the list that the paper uses (7, 57, 46, 80, 86).

Input   $DEVO_PAPER_DATA/aging/aging_coronal.h5ad (Zenodo 13883177)
        $DEVO_PKG/datasets/Bio-Medical-Llama-3-8B_embeddings_{stage,growth_factor}.tsv (label names only)
Output  $DEVO_PAPER_WORK/aging/datasets/aging_moscot_npy/{X.npy, xy.npy, nbr_idx.npy, nbr_idx48.npy, meta.parquet, meta.json,
        moscot_input.h5ad}
"""
import os, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "code"))
from common.paths import DATA as _DATA, WORK as _WORK
WORK = str(_WORK / "aging")   # run directory of the aging chain: datasets/, results/, tables/, <run>/
import os, json
os.environ.setdefault('NUMPY_MADVISE_HUGEPAGE', '0')
for v in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ.setdefault(v, '8')
import numpy as np, pandas as pd, anndata as ad
from sklearn.neighbors import NearestNeighbors
from sklearn.decomposition import PCA

SRC = str(_DATA / 'aging' / 'aging_coronal.h5ad')
OUT = os.environ.get('DEVO_AG_ROOT', f'{WORK}/datasets/aging_moscot_npy')
EMB = os.path.join(os.environ['DEVO_PKG'], 'datasets', 'Bio-Medical-Llama-3-8B_embeddings_{}.tsv')
HELDOUT = ['46', '80', '86']
os.makedirs(OUT, exist_ok=True)

a = ad.read_h5ad(SRC)
X = np.asarray(a.X, dtype=np.float32)
lib = X.sum(1, keepdims=True)
assert (lib > 0).all(), 'cell with zero counts'
X = np.log1p(X / lib * 1e4).astype(np.float32)
o = a.obs
obs = pd.DataFrame({
    'mouse_id': o['mouse_id'].astype(str).values,
    'age': o['age'].astype(float).values,
    'batch': o['batch'].astype(str).values,
    'celltype': o['celltype'].astype(str).values,
    'subregion': o['subregion'].astype(str).values,
})
obs['niche'] = obs.celltype + ' in ' + obs.subregion
xy = np.asarray(a.obsm['spatial'], dtype=np.float32)[:, :2]

ages = sorted(obs.age.unique())
stages = [f'{x:g}' for x in ages]
niches = sorted(obs.niche.unique())
gf_keys = set(pd.read_csv(EMB.format('growth_factor'), sep='\t', index_col=0, usecols=[0]).index)
st_keys = set(pd.read_csv(EMB.format('stage'), sep='\t', index_col=0, usecols=[0]).index)
miss_st = [s for s in stages if f'mouse_stage_{s}' not in st_keys]
assert not miss_st, f'stage embeddings missing: {miss_st}'
miss = [n for n in niches if f'mouse_growth_factor_{n}' not in gf_keys]
cov = 1 - obs.niche.isin(miss).mean()
print(f'niche embeddings: {len(niches) - len(miss)}/{len(niches)} present, covering {cov:.4%} of cells; '
      f'missing -> zero vector: {miss}', flush=True)

# within-section kNN (each mouse is exactly one section)
nbr6 = np.zeros((len(obs), 6), np.int32); nbr48 = np.zeros((len(obs), 48), np.int32)
for m in obs.mouse_id.unique():
    gi = np.where(obs.mouse_id.values == m)[0]
    nn = NearestNeighbors(n_neighbors=49).fit(xy[gi])
    _, ix = nn.kneighbors(xy[gi])
    ix = ix[:, 1:]                                  # drop self
    nbr48[gi] = gi[ix]; nbr6[gi] = gi[ix[:, :6]]
    assert (obs.mouse_id.values[nbr48[gi]] == m).all()

np.save(f'{OUT}/X.npy', X); np.save(f'{OUT}/xy.npy', xy)
np.save(f'{OUT}/nbr_idx.npy', nbr6); np.save(f'{OUT}/nbr_idx48.npy', nbr48)
obs.assign(x=xy[:, 0], y=xy[:, 1]).to_parquet(f'{OUT}/meta.parquet', index=False)

mice = (obs.groupby('mouse_id').agg(age=('age', 'first'), batch=('batch', 'first'), n=('age', 'size'))
        .sort_values('age'))
meta = dict(
    gene_size=int(X.shape[1]), k_nbr=6, genes=a.var_names.tolist(),
    stages=stages, celltypes=niches, ct_column='niche', eval_celltypes=sorted(obs.celltype.unique()),
    stage_u=[(x - ages[0]) / (ages[-1] - ages[0]) for x in ages],
    species='mouse', disease='normal', llm_model='Bio-Medical-Llama-3-8B',
    heldout_sections=HELDOUT,
    sections={m: dict(age=float(r.age), batch=r.batch, n=int(r.n)) for m, r in mice.iterrows()},
)
json.dump(meta, open(f'{OUT}/meta.json', 'w'), indent=1)

# moscot input: PCA fitted on training sections only (held-out sections only projected)
tr = ~obs.mouse_id.isin(HELDOUT).values
pca = PCA(30, random_state=0).fit(X[tr][np.random.RandomState(0).choice(tr.sum(), 200000, replace=False)])
M = ad.AnnData(X=X, obs=obs.set_index(pd.Index([str(i) for i in range(len(obs))])))
M.obsm['spatial'] = xy; M.obsm['X_pca'] = pca.transform(X).astype(np.float32)
M.write_h5ad(f'{OUT}/moscot_input.h5ad')
print(mice.to_string(), flush=True)
print(f'=== DONE {X.shape} -> {OUT} ===', flush=True)
