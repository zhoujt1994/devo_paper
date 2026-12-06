"""Attach the cached SE-600M embeddings to the random-pair build (data preparation; step 2 of methods/2_10_baselines_state.md).

Inputs   argv[1] h5ad with obsm['X_se'] and obsm['X_hvg'] (adjacent build, embedded by run_se_at.sh)
         argv[2] h5ad with obsm['X_hvg'] only (random-pair build)
Output   argv[3] the random-pair h5ad with obsm['X_se'] (may be the same file as argv[2])
Called by run_se_rp_reuse.sh.

Notes of the original script
----------------------------
Attach cached SE embeddings to a re-paired STATE dataset, instead of re-embedding.

A random-pair build contains the SAME unique cells as the adjacent build -- only recombined into
more (source, target) pairs. Re-running `state emb transform` over it would recompute ~2.24M
forward passes (~4.2 h at ~150 cells/s) for vectors we already have.

Match rows by their gene vector: X_hvg is carried through the build unchanged, so a hash of it
identifies the cell. Every row of the new build must find a match -- if any does not, the two
builds are not the same cells and we stop rather than silently embed a subset.

Usage: make_state_se_reuse.py <src_se_h5ad> <new_gene_h5ad> <out_h5ad>
"""
import sys

import anndata as ad
import numpy as np

SRC, NEW, OUT = sys.argv[1], sys.argv[2], sys.argv[3]
# EXACT byte hash, not a random projection. `round(X @ W, 6)` looked adequate and is not: over
# ~249k distinct cells the birthday rate produced a measured ~1/400 collision, i.e. ~5,500 of 2.2M
# rows silently receiving ANOTHER cell's embedding (|diff| 0.34 against a 0.018 mean magnitude,
# while genuine duplicate embeddings of the same cell differ by only 0.016 from bf16). A wrong
# embedding is not detectable downstream -- it is a well-formed vector for the wrong cell.
import hashlib


def key(X, bs=50000):
    out = []
    for i in range(0, len(X), bs):
        blk = np.ascontiguousarray(np.asarray(X[i:i + bs], dtype=np.float32))
        out.extend(hashlib.md5(r.tobytes()).digest() for r in blk)
    return out


src = ad.read_h5ad(SRC)
ks = key(np.asarray(src.obsm["X_hvg"], dtype=np.float32))
se = np.asarray(src.obsm["X_se"], dtype=np.float32)
lut = {}
for i, k in enumerate(ks):
    lut.setdefault(k, i)                       # first occurrence; duplicates share an embedding
print(f"cache: {src.n_obs:,} rows -> {len(lut):,} distinct cells", flush=True)

new = ad.read_h5ad(NEW)
kn = key(np.asarray(new.obsm["X_hvg"], dtype=np.float32))
idx = np.array([lut.get(k, -1) for k in kn])
miss = int((idx < 0).sum())
print(f"new  : {new.n_obs:,} rows, {miss:,} without a cached embedding", flush=True)
if miss:
    raise SystemExit(f"ABORT: {miss} rows have no cached SE embedding -- the two builds are not "
                     f"the same cells. Re-embed rather than guess.")

new.obsm["X_se"] = se[idx]
# VERIFY on a sample: the assigned embedding must belong to a source row whose GENE VECTOR is
# byte-identical. "0 misses" only proves every row found *a* key, not the right one.
_rng = np.random.default_rng(0)
_chk = _rng.choice(new.n_obs, min(2000, new.n_obs), replace=False)
_sh = np.asarray(src.obsm["X_hvg"], dtype=np.float32)
_nh = np.asarray(new.obsm["X_hvg"], dtype=np.float32)
_bad = sum(1 for r in _chk if not np.array_equal(_sh[idx[r]], _nh[r]))
print(f"verify: {len(_chk)} sampled rows, {_bad} whose source gene vector differs", flush=True)
if _bad:
    raise SystemExit(f"ABORT: {_bad}/{len(_chk)} rows mapped to a DIFFERENT cell")
new.X = np.clip(np.expm1(np.asarray(new.obsm["X_hvg"], dtype=np.float32)), 0, None).astype(np.float32)
new.write_h5ad(OUT)
print(f"wrote {OUT}  X_se {new.obsm['X_se'].shape} (reused, 0 forward passes)", flush=True)
