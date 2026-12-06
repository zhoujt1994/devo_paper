#!/usr/bin/env python
"""CellFlow inference on the studies of the organoid five-fold benchmark (step 5 of methods/3_03_organoid_benchmark_comparison_methods.md; called by inference/run_bl_loo_infer.sh).

One-step (default): the source cells of a pair are the Copy file pred_f5_copy_<study>_d<a>_d<b>_unknown.npy, which is frame 0
of the test zarr of the pair in model space, so CellFlow receives the same source cells as Devo and every other method.
Rollout (LOO_MODE=rollout): starts from the rollout Copy file (frame 0 of the rollout zarr, the same cells for every target
day) and feeds each prediction back as the source of the next day.
The model uses the covariates of the embryo benchmark (sp_mouse / sp_zebra / sp_human + target_time). Organoid cells are
human: sp_human = 1, target_time = developmental coordinate u of 'organoid culture day <b>'.
The ODE solve uses max_steps = 4096 (CF_MAX_STEPS) and throw=True, so that an unfinished solve raises an error and is
never saved as a prediction.

Inputs   CF_CKPT (model file), CF_TAG, CF_STUDIES; DEVO_BL_PREFIX (f5_); BASE_SHARED_U=1, BASE_SRC_COND=0
         $DEVO_PAPER_WORK/organoid_disease/fold/preds/pred_f5_copy_<study>_*.npy
         helper module of the baselines group: baseline_cond (u_of_stage)
Outputs  $DEVO_PAPER_WORK/organoid_disease/fold/preds/pred_<TAG>_1s_<study>_d<a>_d<b>_unknown.npy  (one-step)
         $DEVO_PAPER_WORK/organoid_disease/fold/preds/pred_<TAG>_ro_<study>_d<t>_unknown.npy       (rollout)
         each with a .prov.json that records the checkpoint
"""
import os, sys, re, glob, json
from pathlib import Path
_BLP = os.environ.get("DEVO_BL_PREFIX", "f5_")      # prefix of the Copy files that hold the source cells
import numpy as np, pandas as pd, anndata as ad
sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "code"))
sys.path.insert(0, os.environ.get("BL_CODE_DIR", str(Path(__file__).resolve().parents[2] / "baselines" / "lib")))
from common.paths import WORK
import baseline_cond as _BC
assert _BC.SHARED_U and not _BC.SRC_COND, "the shipped arm is aligned u, target u only: BASE_SHARED_U=1 BASE_SRC_COND=0"
PD = os.environ.get("ORG_PRED_DIR", "").strip() or str(WORK / "organoid_disease" / "fold" / "preds")
# Solver step limit: the adaptive solver (Tsit5, rtol 1e-5) needs far more than 20 steps; with a low limit and throw=False it
# returns the state where it stopped. The limit is high and throw=True, so an unfinished solve raises.
MAXS = int(os.environ.get("CF_MAX_STEPS", 4096))
CKPT = os.environ["CF_CKPT"]; TAG = os.environ["CF_TAG"]; STUDIES = os.environ["CF_STUDIES"].split()
import cellflow
cf = cellflow.model.CellFlow.load(CKPT); print(f"loaded {CKPT}", flush=True); n = 0; exp = 0


def STEP(X, d1):
    u = np.float32(_BC.u_of_stage("human", f"organoid culture day {d1}"))
    obs = pd.DataFrame({"control": True, "target_time": u, "sp_mouse": np.float32(0.0), "sp_zebra": np.float32(0.0), "sp_human": np.float32(1.0),
                        "species": "human", "split": "human_0_1"}, index=[str(i) for i in range(len(X))])
    a = ad.AnnData(X=X.astype(np.float32), obs=obs)
    return next(iter(cf.predict(a, sample_rep="X", covariate_data=a.obs, max_steps=MAXS, throw=True).values())).astype(np.float32)


CKPT_PATH = CKPT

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
            json.dump({"ckpt": os.path.realpath(CKPT_PATH), "tag": TAG, "study": st, "day": d, "chain": days, "n": int(len(P)), "max_steps": MAXS, "throw": True}, open(out.replace(".npy", ".prov.json"), "w"))
            n += 1; print(f"saved rollout {st} d{d} |pred-prev|={np.abs(P - X).mean():.4f} |pred-start|={np.abs(P - X0).mean():.4f}", flush=True); X = P
    print(f"LOO_ROLLOUT_DONE tag={TAG} wrote={n} expected={exp}"); assert n == exp and n > 0; sys.exit(0)
for st in STUDIES:
    for f in sorted(glob.glob(f"{PD}/pred_{_BLP}copy_{st}_d*_d*_unknown.npy")):
        m = re.search(r"_d(\d+)_d(\d+)_unknown", os.path.basename(f)); d0, d1 = m.group(1), m.group(2); exp += 1
        X = np.load(f).astype(np.float32); rs = np.expm1(X[:50].astype(np.float64)).sum(1); assert np.allclose(rs, 1e4, rtol=1e-3), (f, rs[:3])
        u = np.float32(_BC.u_of_stage("human", f"organoid culture day {d1}"))
        obs = pd.DataFrame({"control": True, "target_time": u, "sp_mouse": np.float32(0.0), "sp_zebra": np.float32(0.0), "sp_human": np.float32(1.0),
                            "species": "human", "split": "human_0_1"}, index=[str(i) for i in range(len(X))])
        a = ad.AnnData(X=X, obs=obs)
        P = next(iter(cf.predict(a, sample_rep="X", covariate_data=a.obs, max_steps=MAXS, throw=True).values())).astype(np.float32)
        assert P.shape == X.shape and np.isfinite(P).all() and np.abs(P - X).mean() > 0, "prediction is missing, non-finite or a copy of its input"
        out = f"{PD}/pred_{TAG}_1s_{st}_d{d0}_d{d1}_unknown.npy"; np.save(out, P)
        json.dump({"ckpt": os.path.realpath(CKPT), "tag": TAG, "study": st, "pair": [d0, d1], "u_target": float(u), "n": int(len(P)), "max_steps": MAXS, "throw": True}, open(out.replace(".npy", ".prov.json"), "w"))
        n += 1; print(f"saved {st} d{d0}->d{d1} u={u:.3f} |pred-src|={np.abs(P - X).mean():.4f}", flush=True)
print(f"CF_LOO_INFER_DONE tag={TAG} wrote={n} expected={exp}"); assert n == exp and n > 0
