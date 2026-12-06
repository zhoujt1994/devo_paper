#!/usr/bin/env python
"""Predictions of the baselines of Task 7 (specified-fate generation at E8.5a): step 8 of methods/2_07_baselines_copy_resample_1nn.md.

Nothing here computes a metric. The script writes one prediction file per (model tag, source configuration,
specified fate) with the same file names as the Devo predictions of Task 7, and the Task 7 scorers read them.
For every source configuration of `ladder_config.CONFIGS` (a source stage, a source cell type, a list of
fates) the N_SUB = 250 source cells are the first 250 cells of that cell type in frame 0 of the source zarr.

  copy_source   the specified fate is ignored: every fate gets the same source cells back (floor).
  1nn           1-NN (cell retrieval), retrieval in CONDITION space: for a fate f, find the condition (cell
                type) of the retrieval pool whose text embedding has the largest cosine with the embedding of
                f, and emit N_SUB real cells sampled from that condition (with replacement only if the
                condition has fewer than N_SUB cells).
  1nnbulk       1-NN (bulk): the same retrieval, emitted as the mean over ALL cells of the nearest condition,
                repeated N_SUB times. Only its bulk-resolution column (marker correlation) is reported.
  dataceil      Data ceiling: N_SUB real cells of the specified fate itself, drawn from `ceil_pool`.

Retrieval pool of `1nn` and `1nnbulk`: the processed atlas of the SOURCE stage of the
configuration, parsed from the tag (rNE8.0 -> E8.0, naM7.25 -> E7.25), cell types with at least 30 cells, and
WITHOUT the three held-out cell types (first heart field, forebrain/midbrain, hindbrain). A held-out fate, or a
fate that is absent at the source stage, therefore falls back to the nearest condition that is present. All
source stages are training stages; an assertion fails if one is a held-out stage. T7_1NN_POOL=e80 selects a
diagnostic variant (pool fixed at E8.0, tags 1nne80 / 1nnbulke80) that the paper does not use.

Pool of `dataceil`: the cell types with at least 30 cells of the file read as `REAL` below, which is the
processed atlas of stage E8.25 (held-out cell types included). Note that the fates are scored at E8.5a.

Random draws: one numpy generator for the whole run, default_rng(0) for the headline pass and
default_rng(1000 + r) for DEVO_REP=r0|r1|r2; `1nn` and `dataceil` draw from it in loop order, so a replicate
is reproduced only by a complete pass. The paper uses the headline pass, r0 and r1 for `1nn` and `dataceil`
and the headline pass for `1nnbulk` and `copy_source`:
    for R in "" r0 r1; do DEVO_HELDOUT_CT=1 DEVO_REP=$R python gen_baseline_t7.py; done
(DEVO_HELDOUT_CT is not read by this script: the pool always excludes the held-out cell types.)

Environment
    BL_T7_CODE   folder that holds ladder_config.py, the source configurations of Task 7, owned by the
                 scoring code of the embryo group (default: pipeline/embryo/scoring/t7 of this repository)
Input   source zarrs named by ladder_config.CONFIGS; processed atlas of the source stages and of E8.25;
        work/embryo/datasets/GPT_embeddings_growth_factor.tsv (rows `mouse_growth_factor_<cell type>`)
Output  work/baselines/predictions/1nn_sc/t7/pred_1nn[_r<k>]_<tag>_<fate>.npy
        work/baselines/predictions/1nn_bulk/t7/pred_1nnbulk_<tag>_<fate>.npy
        work/baselines/predictions/data_ceiling/t7/pred_dataceil[_r<k>]_<tag>_<fate>.npy
        work/baselines/predictions/copy/t7/pred_copy_source_<tag>_<fate>.npy
        (each 250 x 1925; <fate> = fate name with "/" -> "_" and spaces removed, plus the fate `unknown`)
"""
import os, sys
from pathlib import Path
import numpy as np, pandas as pd, zarr, scanpy as sc

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "lib"))
import bpaths  # noqa: E402
from stages import HELDOUT_STAGES  # noqa: E402

sys.path.insert(0, os.environ.get("BL_T7_CODE", str(bpaths.REPO / "pipeline" / "embryo" / "scoring" / "t7")))
import ladder_config as C  # noqa: E402

HELDOUT = {"first heart field", "forebrain/midbrain", "hindbrain"}
# The held-out cell types are always removed from the retrieval pool. For a fate that is in training the
# nearest condition is the fate itself, so a version without the removal would differ only on the three
# held-out fates, where it would copy the cell type that the models were not allowed to learn.
FULL = True
GF = os.environ.get("DEVO_GF_EMBED_PATH", str(bpaths.GF_EMB))
REAL = str(bpaths.atlas_h5ad("mouse", "E8.25"))
# File-name form of a fate; it must be identical to the one of the Task 7 scorers.
slug = lambda f: f.replace("/", "_").replace(" ", "")
suffix = ""      # one 1nn row; it is always the version without the held-out cell types
OUT = {"copy_source": bpaths.pred_dir("copy", "t7"), "1nn": bpaths.pred_dir("1nn_sc", "t7"),
       "1nnbulk": bpaths.pred_dir("1nn_bulk", "t7"), "dataceil": bpaths.pred_dir("data_ceiling", "t7")}

emb = pd.read_csv(GF, sep="\t", index_col=0)
emb = emb[[str(i).startswith("mouse_growth_factor_") for i in emb.index]]
emb.index = [str(i).replace("mouse_growth_factor_", "").lower() for i in emb.index]
E = emb.values.astype(np.float32); E /= (np.linalg.norm(E, axis=1, keepdims=True) + 1e-8)
conds = list(emb.index)

real = sc.read_h5ad(REAL)
X = np.asarray(real.X.todense() if hasattr(real.X, "todense") else real.X, dtype=np.float32)
rct = real.obs["cell_type"].astype(str).str.lower().values
# The retrieval pool is the source stage of the configuration, which is the stage that the model is given.
_POOLS = {}


import re as _re_st


def _stage_of(tag):
    """ladder tag -> source stage. The trailing number is the stage (rNE8.0 -> E8.0, naM7.25 -> E7.25)."""
    m = _re_st.search(r"[\d.]+$", str(tag))
    assert m, f"cannot read a source stage from tag {tag!r}"
    return "E" + m.group(0)


# Pool variant:
#   src  (default, used by the paper)  the source stage of the configuration
#   e80  (diagnostic)                  E8.0 for every configuration; written under the tags 1nne80 / 1nnbulke80,
#                                      and this pass writes only the 1nn tags
POOL_VARIANT = os.environ.get("T7_1NN_POOL", "src")
assert POOL_VARIANT in ("src", "e80"), f"T7_1NN_POOL must be src|e80, got {POOL_VARIANT!r}"
PSFX = "" if POOL_VARIANT == "src" else POOL_VARIANT
POOL_ONLY = PSFX != ""          # variant pass writes ONLY the 1nn tags


def pool_for(tag):
    st = "E8.0" if POOL_VARIANT == "e80" else _stage_of(tag)
    if st in _POOLS:
        return _POOLS[st]
    assert st not in HELDOUT_STAGES, (
        f"source stage {st} is HELD OUT -- retrieving from it would give 1-NN data no model saw")
    _a = sc.read_h5ad(bpaths.atlas_h5ad("mouse", st))
    _X = np.asarray(_a.X.todense() if hasattr(_a.X, "todense") else _a.X, dtype=np.float32)
    _ct = _a.obs["cell_type"].astype(str).str.lower().values
    _P = {c: _X[_ct == c] for c in np.unique(_ct)
          if (_ct == c).sum() >= 30 and not (FULL and c in HELDOUT)}
    print(f"  pool {st}: {len(_P)} conditions", flush=True)
    _POOLS[st] = _P
    return _P


# `pool` is only reported in the log line below; the retrieval uses pool_for(tag).
pool = {c: X[rct == c] for c in np.unique(rct)
        if (rct == c).sum() >= 30 and not (FULL and c in HELDOUT)}
# The data ceiling keeps the held-out fates: the cell-type holdout is a training-side intervention.
ceil_pool = {c: X[rct == c] for c in np.unique(rct) if (rct == c).sum() >= 30}
# Replicate draws: `1nn` and `dataceil` sample N_SUB cells, so DEVO_REP=r0|r1|r2 writes further draws under
# their own tags. `1nnbulk` and `copy_source` hold no draw and are written by the headline pass only.
REP = os.environ.get("DEVO_REP", "")
assert REP in ("", "r0", "r1", "r2"), f"DEVO_REP must be ''|r0|r1|r2, got {REP!r}"
RSFX = f"_{REP}" if REP else ""
RNG = np.random.default_rng({"": 0, "r0": 1000, "r1": 1001, "r2": 1002}[REP])
print(f"framing={'full holdout' if FULL else 'no holdout'}  retrieval pool: {len(pool)} conditions")

def nearest_condition(f, _pool=None):
    if f not in conds:
        return None, None
    v = E[conds.index(f)]
    cand = [c for c in (_pool if _pool is not None else pool) if c in conds]
    if not cand:
        return None, None
    sims = np.array([float(v @ E[conds.index(c)]) for c in cand])
    j = int(np.argmax(sims))
    return cand[j], float(sims[j])

n = 0
for cfg in C.CONFIGS:
    z = zarr.open(f"{cfg['src']}.zarr", mode="r")
    rc = np.asarray(z["real_cell_type"][:], dtype=str)
    idx = np.where([str(x).lower() == cfg["ct"] for x in rc[:, 0]])[0][:C.N_SUB]
    S = np.asarray(z["video"][idx, 0, :], dtype=np.float32)
    for f in list(cfg["targets"]) + ["unknown"]:
        if not REP:                # deterministic: the exact source cells
            np.save(f"{OUT['copy_source']}/pred_copy_source_{cfg['tag']}_{slug(f)}.npy", S)
        _P = pool_for(cfg['tag'])
        c, sim = nearest_condition(f.lower(), _pool=_P)
        if c is not None:
            R = _P[c]
            sel = RNG.choice(len(R), size=S.shape[0], replace=len(R) < S.shape[0])
            P = R[sel].astype(np.float32)
            np.save(f"{OUT['1nn']}/pred_1nn{suffix}{PSFX}{RSFX}_{cfg['tag']}_{slug(f)}.npy", P)
            # 1-NN (bulk): the same retrieval at bulk resolution, the mean over all cells of the nearest
            # condition, written as N_SUB identical rows so that it passes through the same scorer.
            B = np.repeat(R.mean(0, keepdims=True).astype(np.float32), S.shape[0], axis=0)
            if not REP:            # deterministic: no draw to replicate
                np.save(f"{OUT['1nnbulk']}/pred_1nnbulk{suffix}{PSFX}_{cfg['tag']}_{slug(f)}.npy", B)
            if f.lower() in HELDOUT or c != f.lower():
                print(f"    {cfg['tag']:9s} {f:24s} -> nearest known: {c} (cos {sim:.3f})")
        # Data ceiling: N_SUB real cells of the specified fate itself, scored by the same code path. The draw
        # is a subset of the population that the real centroids are computed from, so it measures sampling noise.
        if f.lower() in ceil_pool and not POOL_ONLY:
            Rf = ceil_pool[f.lower()]
            selc = RNG.choice(len(Rf), size=S.shape[0], replace=len(Rf) < S.shape[0])
            np.save(f"{OUT['dataceil']}/pred_dataceil{suffix}{RSFX}_{cfg['tag']}_{slug(f)}.npy",
                    Rf[selc].astype(np.float32))
        n += 1
print(f"wrote {n} (config, fate) prediction sets x2 baselines  [1nn tag: 1nn{suffix}]")
