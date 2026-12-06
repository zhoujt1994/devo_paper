#!/usr/bin/env python
"""Step 3 of methods/3_02_organoid_benchmark_devo.md: one-step inference of a Devo model on one organoid study.

For every pair of consecutive days of the study (organoid_make_testzarr.eval_pairs) it builds or reuses the 2-frame zarr with
real cells of the source day and generates the cells of the target day with the sampler of the embryo pipeline
(run_inference.run_one_pair; flow matching, source conditioning `isolated`, delta-u conditioning). The sampler is
seeded (DEVO_SAMPLE_SEED, default 0). The latent settings of the checkpoint (DEVO_LATENT, DEVO_LATENT_K, DEVO_LATENT_BASIS) are
read from the environment by the Devo package and must equal those of the training.

Usage   python organoid_infer.py --model_name <tag> --model_path <checkpoint> --organ <study> --cond_mode unknown
Inputs  the checkpoint; atlas files of step 1 of methods/3_01_organoid_atlases_and_trajectories.md; the stage table of the embryo pipeline (DEVO_STAGE_U_PATH)
Output  ORG_PRED_DIR/pred_<tag>_<study>_d<source>_d<target>_unknown.npy   (cells x 1,925 genes, log scale)
        default ORG_PRED_DIR: WORK/organoid_disease/fold/preds
"""
import os, sys, argparse
from pathlib import Path
import numpy as np, torch
_R = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(_R / "code")); sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "modules"))
from common.paths import WORK
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
# folder of the embryo pipeline that holds the inference driver run_inference.py and the stage table
EVAL = os.environ.get("DEVO_EVAL_DIR", str(_R / "pipeline" / "embryo" / "inference"))
STAGE_U = os.environ.get("DEVO_STAGE_U_DEFAULT", str(WORK / "embryo" / "datasets" / "stage_U_label_v2.tsv"))
sys.path.insert(0, EVAL)
import organoid_make_testzarr as MZ

PRED_DIR = os.environ.get("ORG_PRED_DIR", "").strip() or str(WORK / "organoid_disease" / "fold" / "preds")


def sampler_seed():
    """Seed the sampler so re-running inference on the same checkpoint reproduces its numbers.

    Without this, two passes over identical weights draw different noise.
    DEVO_SAMPLE_SEED overrides the default seed 0; "none" gives an unseeded sampler.
    """
    import torch as _th
    v = os.environ.get("DEVO_SAMPLE_SEED", "0").strip()
    if v.lower() in ("none", "off", ""):
        print("  [sampler] UNSEEDED (DEVO_SAMPLE_SEED=none)", flush=True)
        return None
    s = int(v)
    _th.manual_seed(s)
    print(f"  [sampler] seed={s}", flush=True)
    return s


def build_model(model_path, flow_matching=True, source_cond_mode="isolated",
                delta_u_cond=True):
    from devo.script_util import get_default_args
    from devo.model import get_models
    from devo.diffusion import create_diffusion
    from devo.helper import dist_util
    margs = get_default_args()
    margs.update({"gene_size": 1925, "hidden_sizes": 2048, "num_heads": 8,
                  "num_layers": 3, "tahoe": False, "llama": False, "llm_model": "GPT",
                  "source_cond_mode": source_cond_mode})
    if delta_u_cond:
        margs["delta_u_cond"] = True
    model = get_models(margs).to(dist_util.dev())
    dkw = dict(timestep_respacing="")
    if flow_matching:
        dkw["flow_matching"] = True
    diffusion = create_diffusion(**dkw)
    sd = dist_util.load_state_dict(model_path, map_location="cpu")
    # strict=False: checkpoints predate additive params (e.g. null_source, the CFG
    # source-dropout token) which load at zero-init and are unused at inference.
    missing, unexpected = model.load_state_dict(sd, strict=False)
    print(f"  [load] missing={len(missing)} unexpected={len(unexpected)}"
          + (f" missing_ex={missing[:4]}" if missing else ""), flush=True)
    # ZINB checkpoints carry zinb_head.{log_theta,logit_pi}; strict=False drops them as
    # "unexpected", so re-attach for DEVO_ZINB_EMIT (no-op on non-ZINB checkpoints).
    from devo import sample_utils as _su
    _su.attach_zinb_head(model, sd)
    model.eval()
    return model, diffusion


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model_name", required=True)
    ap.add_argument("--model_path", required=True)
    ap.add_argument("--organ", required=True)
    ap.add_argument("--cond_mode", default="unknown")
    ap.add_argument("--notext", action="store_true")
    ap.add_argument("--nodu", action="store_true",
                    help="remove the Delta-u shortcut pathway (DEVO_NO_DELTA_U)")
    ap.add_argument("--nou", action="store_true",
                    help="condition on the LLM stage TEXT only (symmetric partner of\n"
                         "--notext); valid only for DEVO_P_STAGE_U_DROP-trained ckpts")
    ap.add_argument("--flow_matching", default="true")
    ap.add_argument("--source_cond_mode", default="isolated")   # 'legacy' for old diffusion
    ap.add_argument("--delta_u_cond", default="true")           # 'false' for old diffusion
    args = ap.parse_args()

    if args.notext:
        os.environ["DEVO_NO_TEXT_EMBED"] = "1"
    if args.nou:
        os.environ["DEVO_NO_U_EMBED"] = "1"
    if args.nodu:
        os.environ["DEVO_NO_DELTA_U"] = "1"
    os.environ.setdefault("DEVO_STAGE_U_PATH", STAGE_U)
    os.environ.pop("DEVO_ZSCORE_STATS", None)  # lognorm recipe

    import run_inference as RI  # the existing eval driver (for run_one_pair)

    model, diffusion = build_model(args.model_path,
                                   flow_matching=args.flow_matching.lower() == "true",
                                   source_cond_mode=args.source_cond_mode,
                                   delta_u_cond=args.delta_u_cond.lower() == "true")
    os.makedirs(PRED_DIR, exist_ok=True)
    sampler_seed()
    for d0, d1 in MZ.eval_pairs(args.organ):
        out = f"{PRED_DIR}/pred_{args.model_name}_{args.organ}_d{d0}_d{d1}_{args.cond_mode}.npy"
        if os.path.exists(out):   # preemption-resume: skip already-computed pairs
            print(f"  skip existing {os.path.basename(out)}", flush=True)
            continue
        name = MZ.build_pair_zarr(args.organ, d0, d1, args.cond_mode)
        if name is None:
            continue
        # run_one_pair reads TEST_ZARR_DIR; point it at our organoid dir.
        RI.TEST_ZARR_DIR = MZ.TESTZ_DIR
        pred = RI.run_one_pair(model, diffusion, name, "GPT", zscore_stats=None)
        np.save(out, pred)
        print(f"  saved {os.path.basename(out)}  shape={pred.shape}", flush=True)
    print(f"ORGANOID_INFER_DONE {args.model_name} {args.organ}")


if __name__ == "__main__":
    main()
