#!/usr/bin/env python
"""STATE inference on the studies of the organoid five-fold benchmark (step 5 of methods/3_03_organoid_benchmark_comparison_methods.md; called by inference/run_bl_loo_infer.sh).

Same source cells and the same two modes as inference/cellflow_loo_infer.py. The prediction goes through
state_aligned_infer.predict of the baselines group (row-aligned prediction with the given source cells as the control set;
`state tx infer` is not used). The perturbation is the TARGET u as a 1-dimensional feature, as in training; an organoid day
is a new value of that scalar, added to the feature map at run time. batch = human.
STATE_USE_LATENT=1: for embed_key=X_hvg the latent output is the gene space.

Inputs   STATE_MD (run folder), STATE_CKPT, STATE_PERT_FEATURES, STATE_TAG_LOO, STATE_STUDIES; DEVO_BL_PREFIX (f5_); BASE_SHARED_U=1
         $DEVO_PAPER_WORK/organoid_disease/fold/preds/pred_f5_copy_<study>_*.npy
         helper modules of the baselines group: baseline_cond (u_of_stage), state_aligned_infer (predict, pert_map, CKPT)
Outputs  $DEVO_PAPER_WORK/organoid_disease/fold/preds/pred_<TAG>_1s_<study>_d<a>_d<b>_unknown.npy  (one-step)
         $DEVO_PAPER_WORK/organoid_disease/fold/preds/pred_<TAG>_ro_<study>_d<t>_unknown.npy       (rollout)
         each with a .prov.json that records the checkpoint
"""
import os, sys, re, glob, json
from pathlib import Path
_BLP = os.environ.get("DEVO_BL_PREFIX", "f5_")      # prefix of the Copy files that hold the source cells
import numpy as np
os.environ["STATE_NO_RUN"] = "1"; os.environ.setdefault("STATE_USE_LATENT", "1")
sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "code"))
_BLD = os.environ.get("BL_CODE_DIR", str(Path(__file__).resolve().parents[2] / "baselines" / "lib"))
sys.path.insert(0, os.environ.get("BL_INFER_DIR", str(Path(_BLD).parent / "inference"))); sys.path.insert(0, _BLD)      # state_aligned_infer.py, baseline_cond.py
from common.paths import WORK
import baseline_cond as _BC
assert _BC.SHARED_U, "BASE_SHARED_U=1 required"
TAG = os.environ["STATE_TAG_LOO"]; STUDIES = os.environ["STATE_STUDIES"].split(); BATCH = os.environ.get("STATE_BATCH", "human")
PD = os.environ.get("ORG_PRED_DIR", "").strip() or str(WORK / "organoid_disease" / "fold" / "preds")
sys.argv = [sys.argv[0], BATCH]
import state_aligned_infer as SAI
dim = len(np.atleast_1d(np.asarray(next(v for k, v in SAI.pert_map.items() if k != "control"), dtype=np.float32))); assert dim == 1, f"expected 1-dim target-u features, got {dim}"
n = 0; exp = 0


def STEP(X, d1):
    u = float(_BC.u_of_stage("human", f"organoid culture day {d1}")); lab = f"to_organoid_day_{d1}"; SAI.pert_map[lab] = [u]
    return SAI.predict(X.astype(np.float32), lab, BATCH).astype(np.float32)


CKPT_PATH = SAI.CKPT

# ---- LOO_MODE=rollout: iterative prediction from the first day of the held-out study, as the Devo rollout does. Start cells = the rollout Copy
# file (frame 0 of the rollout zarr, the cells that Devo's rollout starts from; identical for every target day). Each step feeds the previous
# PREDICTION back as the source and sets the target u of the next day. Output: preds/pred_<TAG>_ro_<study>_d<t>_unknown.npy for every day after the first.
if os.environ.get("LOO_MODE", "onestep") == "rollout":
    for st in STUDIES:
        fs = [f for f in glob.glob(f"{PD}/pred_{_BLP}copy_{st}_d*_unknown.npy") if re.fullmatch(rf"pred_{_BLP}copy_{st}_d\d+_unknown\.npy", os.path.basename(f))]
        days = sorted(int(re.search(r"_d(\d+)_unknown", os.path.basename(f)).group(1)) for f in fs); assert len(days) >= 1, st
        X0 = np.load(f"{PD}/pred_{_BLP}copy_{st}_d{days[0]}_unknown.npy").astype(np.float32)
        for d in days[1:]:
            assert np.array_equal(X0, np.load(f"{PD}/pred_{_BLP}copy_{st}_d{d}_unknown.npy")), "the rollout copy file must be the same start cells for every day"
        rs = np.expm1(X0[:50].astype(np.float64)).sum(1); assert np.allclose(rs, 1e4, rtol=1e-3), (st, rs[:3]); X = X0
        for d in days:
            exp += 1; P = STEP(X, d); assert P.shape == X.shape and np.isfinite(P).all() and np.abs(P - X).mean() > 0, "prediction is missing, non-finite or a copy of its input"
            out = f"{PD}/pred_{TAG}_ro_{st}_d{d}_unknown.npy"; np.save(out, P)
            json.dump({"ckpt": os.path.realpath(CKPT_PATH), "tag": TAG, "study": st, "day": d, "chain": days, "n": int(len(P))}, open(out.replace(".npy", ".prov.json"), "w"))
            n += 1; print(f"saved rollout {st} d{d} |pred-prev|={np.abs(P - X).mean():.4f} |pred-start|={np.abs(P - X0).mean():.4f}", flush=True); X = P
    print(f"LOO_ROLLOUT_DONE tag={TAG} wrote={n} expected={exp}"); assert n == exp and n > 0; sys.exit(0)
for st in STUDIES:
    for f in sorted(glob.glob(f"{PD}/pred_{_BLP}copy_{st}_d*_d*_unknown.npy")):
        m = re.search(r"_d(\d+)_d(\d+)_unknown", os.path.basename(f)); d0, d1 = m.group(1), m.group(2); exp += 1
        X = np.load(f).astype(np.float32); u = float(_BC.u_of_stage("human", f"organoid culture day {d1}")); lab = f"to_organoid_day_{d1}"; SAI.pert_map[lab] = [u]
        P = SAI.predict(X, lab, BATCH).astype(np.float32)
        assert P.shape == X.shape and np.isfinite(P).all() and np.abs(P - X).mean() > 0, "prediction is missing, non-finite or a copy of its input"
        out = f"{PD}/pred_{TAG}_1s_{st}_d{d0}_d{d1}_unknown.npy"; np.save(out, P)
        json.dump({"ckpt": os.path.realpath(SAI.CKPT), "tag": TAG, "study": st, "pair": [d0, d1], "u_target": u, "n": int(len(P))}, open(out.replace(".npy", ".prov.json"), "w"))
        n += 1; print(f"saved {st} d{d0}->d{d1} u={u:.3f} |pred-src|={np.abs(P - X).mean():.4f}", flush=True)
print(f"STATE_LOO_INFER_DONE tag={TAG} wrote={n} expected={exp}"); assert n == exp and n > 0
