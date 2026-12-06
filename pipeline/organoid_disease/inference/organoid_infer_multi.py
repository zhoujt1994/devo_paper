#!/usr/bin/env python
"""One-step Devo inference for several checkpoints in one process (step 6 of methods/3_05_glioblastoma_organoids.md; called by run_d1_jacob.sh).

The model is built once, the test zarr of every (source day, target day) pair of the study is built once (or reused), and
each checkpoint is then loaded into the same model and sampled. The sampler is seeded before every (checkpoint, pair)
(DEVO_SAMPLE_SEED, default 0), so a result does not depend on its position in the list.

Sampling itself is done by `run_inference.run_one_pair` of the embryo inference code and by the
Devo package (`devo.sample_utils`).

Inputs   --specs "name1=/path/model_stepN.pt,name2=..."   checkpoints
         --organ <study key of modules/organoid_common.py>; pairs from modules/organoid_make_testzarr.py eval_pairs
Outputs  $ORG_PRED_DIR/pred_<name>_<organ>_d<src>_d<tgt>_<cond_mode>.npy

    python inference/organoid_infer_multi.py --organ gbm_8165C --cond_mode unknown --specs "name1=/path/model_step040000.pt"
"""
import argparse
import os
import sys
from pathlib import Path

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "modules"))
# folder of the embryo pipeline that holds the inference driver run_inference.py
EVAL = os.environ.get("DEVO_EVAL_DIR", str(Path(__file__).resolve().parents[3] / "pipeline" / "embryo" / "inference"))
sys.path.insert(0, EVAL)
import organoid_make_testzarr as MZ
from organoid_infer import build_model, PRED_DIR, STAGE_U, sampler_seed


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--specs", required=True, help="comma list of name=/path/model_stepN.pt")
    ap.add_argument("--organ", required=True)
    ap.add_argument("--cond_mode", default="unknown")
    ap.add_argument("--notext", action="store_true")
    ap.add_argument("--flow_matching", default="true")
    ap.add_argument("--source_cond_mode", default="isolated")
    ap.add_argument("--delta_u_cond", default="true")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    specs = []
    for tok in a.specs.split(","):
        tok = tok.strip()
        if not tok:
            continue
        nm, _, pth = tok.partition("=")
        if not os.path.exists(pth):
            print(f"  MISSING checkpoint, skipping: {pth}", flush=True); continue
        specs.append((nm, pth))
    if not specs:
        print("NO VALID CHECKPOINTS", file=sys.stderr); sys.exit(1)

    if a.notext:
        os.environ["DEVO_NO_TEXT_EMBED"] = "1"
    os.environ.setdefault("DEVO_STAGE_U_PATH", STAGE_U)
    os.environ.pop("DEVO_ZSCORE_STATS", None)
    os.environ.setdefault("DEVO_SAMPLE_SEED", str(a.seed))

    from devo.helper import dist_util
    from devo import sample_utils
    import run_inference as RI

    # ---- built once ----
    model, diffusion = build_model(specs[0][1],
                                   flow_matching=a.flow_matching.lower() == "true",
                                   source_cond_mode=a.source_cond_mode,
                                   delta_u_cond=a.delta_u_cond.lower() == "true")
    pairs = list(MZ.eval_pairs(a.organ))
    zarrs = {}
    for d0, d1 in pairs:                       # the zarr is kept on disk
        nm = MZ.build_pair_zarr(a.organ, d0, d1, a.cond_mode)
        if nm is not None:
            zarrs[(d0, d1)] = nm
    RI.TEST_ZARR_DIR = MZ.TESTZ_DIR
    os.makedirs(PRED_DIR, exist_ok=True)
    print(f"  {len(zarrs)}/{len(pairs)} pair zarrs ready, {len(specs)} checkpoints", flush=True)

    done = 0
    for nm, pth in specs:
        if pth != specs[0][1]:                 # the model already holds the weights of the first checkpoint
            sd_ = dist_util.load_state_dict(pth, map_location="cpu")
            model.load_state_dict(sd_, strict=False)
            sample_utils.attach_zinb_head(model, sd_)
            model.eval()
        n = 0
        for (d0, d1), zname in zarrs.items():
            out = f"{PRED_DIR}/pred_{nm}_{a.organ}_d{d0}_d{d1}_{a.cond_mode}.npy"
            if os.path.exists(out):
                n += 1; continue
            sampler_seed()                     # the same seed before every (checkpoint, pair)
            pred = RI.run_one_pair(model, diffusion, zname, "GPT", zscore_stats=None)
            np.save(out, pred); n += 1
        done += 1
        print(f"  [{done}/{len(specs)}] {nm}: {n}/{len(zarrs)} pairs", flush=True)
    print(f"ORGANOID_INFER_MULTI_DONE {a.organ} {done}/{len(specs)}")


if __name__ == "__main__":
    main()
