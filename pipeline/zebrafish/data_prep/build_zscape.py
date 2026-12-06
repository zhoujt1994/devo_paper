"""Step 1 of methods/4b_01_zebrafish_atlas_and_designs.md. Build the zebrafish knockout atlas (ZSCAPE perturbation atlas) from the downloaded raw counts.

The cells are restricted to the 2,686,684 cells of the processed file that CellFlow distributes (zesta.h5ad), in the same
order, and the condition columns of that file are carried over. Genes are mapped to the 1,925-gene panel (zf_gene_map.py).

Inputs:  $DEVO_PAPER_DATA/zscape/trapnell_s3/zscape_perturb_full_{raw_counts.mtx.gz, cell_metadata.csv.gz, gene_metadata.csv.gz}
         $DEVO_PAPER_DATA/zscape/zesta.h5ad
Outputs ($DEVO_PAPER_WORK/zebrafish/data/):
  zscape_raw_full.h5ad      cells x 32,031 genes, raw integer counts (csr float32), obs = the atlas metadata (with `embryo`,
                            `expt`) + the columns gene_target_1/2, gene1+gene2, condition, is_control, logtime, Oligo of zesta.h5ad
  zscape_1925_lognorm.h5ad  cells x 1,925 (human symbols): paralog columns merged by the mean of raw counts ->
                            normalize_total(1e4) over the 1,925 -> log1p. obsm['X_aligned'] copied from zesta.h5ad.
  gene_map_1925.csv         ENSDARG -> zebrafish symbol -> human symbol -> panel column (stored as source_data/zebrafish/gene_map_1925.csv)
Usage: python pipeline/zebrafish/data_prep/build_zscape.py        (resources used: 16 CPU, 34 GB, 4 min)
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "code"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))      # pipeline/zebrafish: zscape_common
from common.paths import DATA, WORK, SRC
import zscape_common as ZC
B = ZC.B
import os, gzip, time, numpy as np, pandas as pd, scipy.sparse as sp, anndata as ad
from zf_gene_map import build_map, to_1925
B = f'{ZC.B}/data'; os.makedirs(B, exist_ok=True)
S3 = f'{ZC.DL}/trapnell_s3'
t0 = time.time()
genes = pd.read_csv(f'{S3}/zscape_perturb_full_gene_metadata.csv.gz')
cells = pd.read_csv(f'{S3}/zscape_perturb_full_cell_metadata.csv.gz', low_memory=False)
print('genes', genes.shape, 'cells', cells.shape, f'{time.time()-t0:.0f}s', flush=True)
with gzip.open(f'{S3}/zscape_perturb_full_raw_counts.mtx.gz', 'rt') as f:
    hdr = f.readline()
    while True:
        line = f.readline()
        if not line.startswith('%'):
            break
    nr, nc, nnz = map(int, line.split())
    print('mtx', nr, nc, nnz, flush=True)
    assert nr == len(genes) and nc == len(cells), (nr, nc, len(genes), len(cells))
    I = np.empty(nnz, np.int32); J = np.empty(nnz, np.int32); V = np.empty(nnz, np.float32)
    k = 0
    for ch in pd.read_csv(f, sep=' ', header=None, names=['i', 'j', 'v'], dtype={'i': np.int32, 'j': np.int32, 'v': np.float32},
                          chunksize=50_000_000, engine='c'):
        n = len(ch); I[k:k+n] = ch['i'].values - 1; J[k:k+n] = ch['j'].values - 1; V[k:k+n] = ch['v'].values; k += n
        print(f'  parsed {k:,}/{nnz:,}  {time.time()-t0:.0f}s', flush=True)
assert k == nnz, (k, nnz)
X = sp.csr_matrix((V, (J, I)), shape=(nc, nr)); del I, J, V
print('csr built', X.nnz, f'{time.time()-t0:.0f}s', flush=True)
assert X.nnz == nnz

# restrict to CellFlow's zesta cell set and carry its condition columns
z = ad.read_h5ad(f'{ZC.DL}/zesta.h5ad', backed='r')
zo = z.obs[['gene_target_1', 'gene_target_2', 'gene1+gene2', 'condition', 'is_control', 'first_t_control', 'logtime', 'Oligo', 'hash_plate']].copy()
pos = pd.Index(cells['cell']).get_indexer(zo.index)
print('zesta cells', len(zo), 'found in raw', int((pos >= 0).sum()), flush=True)
assert (pos >= 0).all()
X = X[pos]
obs = cells.iloc[pos].reset_index(drop=True); obs.index = zo.index.astype(str)
assert (obs['cell'].values == zo.index.values).all()
for c in zo.columns:
    obs[c] = zo[c].values
# sanity: shared columns agree
for c in ['timepoint', 'cell_type_broad', 'n.umi']:
    a = obs[c].astype(str).values; b = z.obs[c].astype(str).values
    print(f'  agree {c}: {np.mean(a == b):.6f}', flush=True)
# n.umi check against the raw row sums
print('  rowsum==n.umi frac', float(np.mean(np.isclose(np.asarray(X.sum(1)).ravel(), obs['n.umi'].values))), flush=True)
for c in obs.columns:
    if obs[c].dtype == object:
        obs[c] = obs[c].astype(str)
var = genes.set_index('id'); var.index = var.index.astype(str)
var['gene_short_name'] = var['gene_short_name'].astype(str)
var['num_cells_expressed'] = var['num_cells_expressed'].astype(str)
raw = ad.AnnData(X=X, obs=obs, var=var)
raw.write_h5ad(f'{B}/zscape_raw_full.h5ad')
print('wrote raw', raw.shape, f'{time.time()-t0:.0f}s', flush=True)

cols, filt, how = build_map(list(var.index), fallback_symbols=list(var['gene_short_name']))
gm = pd.DataFrame({'ensembl': var.index, 'zf_symbol': var['gene_short_name'].values, 'col1925': cols,
                   'human': [filt[c] if c >= 0 else '' for c in cols], 'symbol_source': how})
gm.to_csv(f'{B}/gene_map_1925.csv', index=False)
cov = np.zeros(1925, bool); cov[cols[cols >= 0]] = True
print('1925 coverage:', int(cov.sum()), 'mapped zf genes:', int((cols >= 0).sum()),
      'via fallback symbol:', int(((cols >= 0) & (how == 'fallback')).sum()), flush=True)
L = to_1925(X, cols)
ln = ad.AnnData(X=L, obs=obs.copy(), var=pd.DataFrame({'covered': cov}, index=filt))
ln.obsm['X_aligned'] = np.asarray(z.obsm['X_aligned'], dtype=np.float32)
ln.uns['recipe'] = 'ENSDARG->symbol(mygene, fallback gene_short_name)->human(HOM, last-wins)->merge duplicates by MEAN of raw counts->subset 1925->normalize_total 1e4->log1p'
ln.write_h5ad(f'{B}/zscape_1925_lognorm.h5ad')
e = np.expm1(L[:2000].toarray()).sum(1)
print('wrote lognorm', ln.shape, 'expm1 rowsum min/max', e.min(), e.max(), f'{time.time()-t0:.0f}s', flush=True)
print('BUILD_DONE')
