"""Step 1 of methods/4b_02_zebrafish_training_and_predictions.md. Devo training zarr for one held-out set (training list of splits/v3/<H>.json). T=2 rows (frame 0 = source,
frame 1 = target), RANDOM cell pairing (no optimal transport), 3,000 rows per (source condition, target condition) pair,
seed 20261119.
Pair types (all from training conditions only):
  dev     control@s -> control@t, every s < t                         drug [none, none]
  ko      plate-matched control@h -> ko@h (same stage, delta-u 0)     drug [none, ko]     (the S1 source definition)
  kotime  ko@s -> ko@t, every s < t                                    drug [ko, ko]
  cross   control@s -> ko@t, every s < t (pooled controls)             drug [none, ko]     (needed for S2 one-step and rollout)
Labels: species 'zebrafish'; stage 'hours postfertilization <h>'; disease 'healthy'; growth_factor 'unknown';
real_cell_type = cell_type_broad (lower case); split 'train'; neigh_graph 'none'.
Rows are permuted once (seed) and written in 256-row chunks, Blosc zstd 5.

Inputs:  $DEVO_PAPER_WORK/zebrafish/data/zscape_1925_lognorm.h5ad, $DEVO_PAPER_WORK/zebrafish/splits/v3/<H>.json (step 4 of methods/4b_01_zebrafish_atlas_and_designs.md)
Outputs: $DEVO_PAPER_WORK/zebrafish/data/devo_zarr/zscape_<H>_train.zarr and zscape_<H>_train_summary.csv
Usage: python pipeline/zebrafish/data_prep/build_devo_zarr.py <H1|H2|H2strict|H3|H4>   (resources used: 4 CPU, 24 GB, 10 min each)
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "code"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))      # pipeline/zebrafish: zscape_common
from common.paths import DATA, WORK, SRC
import zscape_common as ZC
B = ZC.B
import os, json, time, numpy as np, pandas as pd, zarr
os.makedirs(f'{ZC.B}/data/devo_zarr', exist_ok=True)
H = sys.argv[1]; PER = 3000; rng = np.random.default_rng(20261119); t0 = time.time()
train = json.load(open(f'{B}/splits/v3/{H}.json'))['train']
a = ZC.adata(); X = a.X; ct = a.obs['cell_type_broad'].astype(str).str.lower().values
plate = np.array([e.split('_')[2] for e in a.obs['Oligo'].astype(str).values])
conds = [(c.split('@')[0], int(c.split('@')[1])) for c in train]; kos = sorted({k for k, _ in conds if k != 'control'})
cst = sorted(h for k, h in conds if k == 'control')
def pmc(k, h):
    pl = sorted(set(plate[ZC.rows_of(f'{k}@{h}')])); s = f'control@{h}~' + '+'.join(pl)
    try:
        return s if len(ZC.rows_of(s)) >= 300 else f'control@{h}'
    except KeyError:
        return f'control@{h}'
pairs = []
for i, s in enumerate(cst):
    for t in cst[i + 1:]: pairs.append(('dev', f'control@{s}', f'control@{t}', 'none', 'none'))
for k in kos:
    ks = sorted(h for kk, h in conds if kk == k)
    for h in ks:
        if h in cst: pairs.append(('ko', pmc(k, h), f'{k}@{h}', 'none', k))
    for i, s in enumerate(ks):
        for t in ks[i + 1:]: pairs.append(('kotime', f'{k}@{s}', f'{k}@{t}', k, k))
    for s in cst:
        for t in ks:
            if s < t: pairs.append(('cross', f'control@{s}', f'{k}@{t}', 'none', k))
N = len(pairs) * PER; G = a.n_vars
print(H, len(pairs), 'pairs ->', N, 'rows', pd.Series([p[0] for p in pairs]).value_counts().to_dict(), flush=True)
src_ix, tgt_ix, meta = [], [], []
for typ, s, t, ds, dt in pairs:
    si, ti = ZC.rows_of(s), ZC.rows_of(t)
    src_ix.append(rng.choice(si, PER, replace=len(si) < PER)); tgt_ix.append(rng.choice(ti, PER, replace=len(ti) < PER))
    meta += [(typ, s, t, ds, dt)] * PER
src_ix = np.concatenate(src_ix); tgt_ix = np.concatenate(tgt_ix); meta = np.array(meta, dtype=object)
perm = rng.permutation(N); src_ix, tgt_ix, meta = src_ix[perm], tgt_ix[perm], meta[perm]
out = f'{B}/data/devo_zarr/zscape_{H}_train.zarr'
root = zarr.open_group(out, mode='w'); CH = 256
comp = zarr.codecs.BloscCodec(cname='zstd', clevel=5, shuffle=zarr.codecs.BloscShuffle.shuffle)
v = root.create_array('video', shape=(N, 2, G), chunks=(CH, 2, G), dtype='float32', compressors=comp)
stage = lambda c: 'hours postfertilization ' + c.split('~')[0].split('@')[1]
S = {k: np.empty((N, 2), dtype='S128') for k in ('species', 'stage', 'drug', 'disease', 'growth_factor', 'real_cell_type', 'split', 'neigh_graph')}
for k, val in (('species', b'zebrafish'), ('disease', b'healthy'), ('growth_factor', b'unknown'), ('split', b'train'), ('neigh_graph', b'none')):
    S[k][:] = val
S['stage'][:, 0] = [stage(m[1]).encode() for m in meta]; S['stage'][:, 1] = [stage(m[2]).encode() for m in meta]
S['drug'][:, 0] = [m[3].encode() for m in meta]; S['drug'][:, 1] = [m[4].encode() for m in meta]
S['real_cell_type'][:, 0] = [c.encode()[:128] for c in ct[src_ix]]; S['real_cell_type'][:, 1] = [c.encode()[:128] for c in ct[tgt_ix]]
BL = 65536
for b0 in range(0, N, BL):
    sl = slice(b0, min(N, b0 + BL)); blk = np.empty((sl.stop - sl.start, 2, G), np.float32)
    for f, ix in ((0, src_ix[sl]), (1, tgt_ix[sl])):
        o = np.argsort(ix); rows = np.asarray(X[ix[o]].toarray(), np.float32); inv = np.empty_like(o); inv[o] = np.arange(len(o)); blk[:, f] = rows[inv]
    v[sl] = blk; print(f'  wrote {sl.stop}/{N}  {time.time()-t0:.0f}s', flush=True)
for k, arr in S.items():
    root.create_array(k, data=arr, chunks=(CH, 2))
zarr.consolidate_metadata(out)
pd.DataFrame(pairs, columns=['type', 'source', 'target', 'drug_src', 'drug_tgt']).assign(rows=PER).to_csv(out.replace('.zarr', '_summary.csv'), index=False)
chk = np.expm1(np.asarray(v[:64]).astype(np.float64)).sum(-1); assert np.allclose(chk, 1e4, rtol=1e-3), chk
print('BUILD_ZARR_DONE', H, N, f'{time.time()-t0:.0f}s')
