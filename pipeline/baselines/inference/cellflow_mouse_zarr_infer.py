#!/usr/bin/env python
"""CellFlow one-step inference on the six mouse test pairs (Tasks 1 and 5).

The source cells are frame 0 of each evaluation zarr (2,500 cells), so that row i of the prediction descends from row i
of the zarr; the cell type transition scorer (Task 5) needs this row alignment.

Usage   python cellflow_mouse_zarr_infer.py <gene|pca|vae>
Env     CF_CKPT_DIR, CF_PRED_PREFIX   checkpoint = <CF_CKPT_DIR>/<CF_PRED_PREFIX>_CellFlow.pkl
        CF_OUT_TAG                    tag of the prediction files (benchmark: cf_<space>_alnu_s<seed>_it180000)
        CF_BASIS / CF_VAEPARAMS       latent projection for pca / vae (lib/cf_projection.py)
        CF_NO_CLIP=1                  no clip of the decoded values at 0 (benchmark setting)
        BASE_SHARED_U, BASE_SRC_COND  conditioning, as in training (benchmark: 1 and 0)
        CF_MAX_STEPS                  maximum number of solver steps (default 4096)
        INFER_FORCE=1                 recompute targets that already have a complete file
Inputs  work/embryo/scores/ref/test_zarrs/<src>_<tgt>_unknown.zarr; the checkpoint
Outputs work/baselines/predictions/cellflow/pred_<CF_OUT_TAG>_<tgt>_unknown.npy  [2500, 1925], float32
Step    3 of methods/2_09_baselines_cellflow.md (launched by inference/run_cf_benchmark_infer.sh -> inference/run_cf_arm_infer.sh).
"""
import os, sys, numpy as np, pandas as pd, anndata as ad, zarr
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "lib"))
import bpaths
from baseline_data import stage_time
# One implementation of the latent projection: the pca and vae models flow-match in a latent space.
from cf_projection import _projection

SPACE = sys.argv[1] if len(sys.argv) > 1 else "gene"
# The checkpoint and the output tag are named by the caller, so that every task reads the same checkpoint.
CK = os.environ["CF_CKPT_DIR"]
TZD = str(bpaths.TEST_ZARR)
EP = str(bpaths.pred_dir("cellflow"))
_ENC, _DEC, _REP = _projection(SPACE)
PREFIX = os.environ["CF_PRED_PREFIX"]
# The conditioning comes from baseline_cond, the module that the training scripts use, so that a model is
# inferred on the coordinate that it was trained with.
import baseline_cond as _BC
_SRC_COND = _BC.SRC_COND
print(f"[cond] {_BC.describe()}", flush=True)
tn = lambda t: _BC.u_of("mouse", t)

import cellflow
cf = cellflow.model.CellFlow.load(f"{CK}/{PREFIX}_CellFlow.pkl")
print(f"loaded {PREFIX}", flush=True)

PAIRS = [("E5.25", "E4.5"), ("E6.75", "E6.5"), ("E7.75", "E7.5"),
         ("E8.25", "E8.0"), ("E8.5a", "E8.25"), ("E13.5", "E12.5")]
# Per-target cache: a restarted job does not redo targets that already have a complete file
# (the row count is checked, so a truncated file is recomputed). INFER_FORCE=1 overrides.
def _cached(_path, _rows):
    if os.environ.get("INFER_FORCE") == "1" or not os.path.exists(_path):
        return False
    try:
        _a = np.load(_path, mmap_mode="r")
        return _a.ndim == 2 and _a.shape[0] == _rows
    except Exception:
        return False


_TAG0 = os.environ["CF_OUT_TAG"]
for tgt, src in PAIRS:
    zp = f"{TZD}/{src}_{tgt}_unknown.zarr"
    X = np.asarray(zarr.open(zp, mode="r")["video"][:, 0, :], dtype=np.float32)
    if _cached(f"{EP}/pred_{_TAG0}_{tgt}_unknown.npy", len(X)):
        print(f"  cached {tgt} -- skipping", flush=True)
        continue
    _Xin = _ENC(X)
    a = ad.AnnData(X=_Xin, obs=pd.DataFrame(
        {"control": True, "target_time": np.float32(tn(stage_time(tgt))),
         **({"source_time": np.float32(tn(stage_time(src))),
             "delta_time": np.float32(tn(stage_time(tgt)) - tn(stage_time(src)))}
            if _SRC_COND else {}),
         "sp_mouse": np.float32(1.0), "sp_zebra": np.float32(0.0), "sp_human": np.float32(0.0),
         "species": "mouse", "split": "mouse_0"},
        index=[str(i) for i in range(len(X))]))
    if _REP != 'X':
        a.obsm[_REP] = _Xin
    P = next(iter(cf.predict(a, sample_rep=_REP, covariate_data=a.obs,
                             max_steps=int(os.environ.get("CF_MAX_STEPS", 4096)), throw=True).values())).astype(np.float32)
    P = _DEC(P)
    _tag = _TAG0
    np.save(f"{EP}/pred_{_tag}_{tgt}_unknown.npy", P)
    print(f"saved {tgt} {P.shape} |pred-src|={np.abs(P-X).mean():.4f}", flush=True)
print("CFZ_DONE")
# Solver limit: `predict` runs the adaptive ODE solve with CF_MAX_STEPS (default 4096, the default of diffrax) and throw=True, so that a
# solve that does not finish raises an error. A small max_steps with throw=False returns the state of an unfinished solve without any error.
