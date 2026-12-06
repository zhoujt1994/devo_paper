#!/usr/bin/env python
"""Step 3 of methods/3_02_organoid_benchmark_devo.md: rollout of a Devo model over all days of one organoid study.

Frame 0 holds up to 2,500 real cells of the start day (ORG_ROLLOUT_START_DAY; the launchers pass the first day of the study).
devo.sample_utils.sample_sequence then generates every later day from the model's own output of the preceding day. The sampler
is seeded (DEVO_SAMPLE_SEED, default 0).

Usage   ORG_ROLLOUT_START_DAY=<d0> python organoid_rollout.py --model_name <tag>_ro --model_path <checkpoint> --organ <study> --cond_mode unknown
Output  ORG_PRED_DIR/chain/chain_<tag>_ro_<study>_d<day>_unknown_from<d0>.npy   one file per generated day (ORG_ROLLOUT_SAVE_ALL=1)
        (the launcher copies them to ORG_PRED_DIR/pred_<tag>_ro_<study>_d<day>_unknown.npy, the name that the scorer reads)
"""
import os, sys, argparse
from pathlib import Path
import numpy as np, torch
_R = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(_R / "code")); sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "modules"))
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
# folder of the embryo pipeline that holds the inference driver run_inference.py and the stage table
EVAL = os.environ.get("DEVO_EVAL_DIR", str(_R / "pipeline" / "embryo" / "inference"))
from common.paths import WORK
STAGE_U = os.environ.get("DEVO_STAGE_U_DEFAULT", str(WORK / "embryo" / "datasets" / "stage_U_label_v2.tsv"))
sys.path.insert(0, EVAL)
import organoid_make_testzarr as MZ
import organoid_common as OC
from organoid_infer import build_model, PRED_DIR, sampler_seed, STAGE_U


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model_name", required=True)
    ap.add_argument("--model_path", required=True)
    ap.add_argument("--organ", required=True)
    ap.add_argument("--cond_mode", default="unknown")
    ap.add_argument("--notext", action="store_true")
    ap.add_argument("--flow_matching", default="true")
    ap.add_argument("--source_cond_mode", default="isolated")
    ap.add_argument("--delta_u_cond", default="true")
    args = ap.parse_args()

    if args.notext:
        os.environ["DEVO_NO_TEXT_EMBED"] = "1"
    os.environ.setdefault("DEVO_STAGE_U_PATH", STAGE_U)
    os.environ.pop("DEVO_ZSCORE_STATS", None)

    from devo import utils, sample_utils

    model, diffusion = build_model(args.model_path,
                                   flow_matching=args.flow_matching.lower() == "true",
                                   source_cond_mode=args.source_cond_mode,
                                   delta_u_cond=args.delta_u_cond.lower() == "true")
    # ORG_ROLLOUT_START_DAY: begin the chain at this day. Frame 0 holds real cells of that day.
    _sd_raw = os.environ.get("ORG_ROLLOUT_START_DAY", "").strip()
    _sd = None
    if _sd_raw:
        _chain = MZ.rollout_chain(args.organ)
        _sd = int(_sd_raw)
        if _sd not in _chain:
            raise ValueError(f"ORG_ROLLOUT_START_DAY={_sd} not in {args.organ} chain {_chain}")
        _days = _chain[_chain.index(_sd):]
        name, days = MZ.build_rollout_zarr(args.organ, args.cond_mode, days=_days,
                                           name_suffix=f"_from{_sd}")
        print(f"  rollout START DAY {_sd}: {len(days)} frames", flush=True)
    else:
        name, days = MZ.build_rollout_zarr(args.organ, args.cond_mode)
    td = utils.get_test_data(output_dir=MZ.TESTZ_DIR + "/", output_name=name + ".zarr",
                             disease=False, llm_model="GPT")
    videos, frames, stages, species, gfs, diseases, drugs, stage_us = td[:8]
    # Test zarrs hold RAW COUNTS (load_organoid_adata leaves X = layers[counts]; the
    # normalisation lives in load_stage_matrix, which the zarr builders never call),
    # while the model was trained on log1p(TP10K). Convert at the consumer boundary so
    # a zarr may hold either representation. Idempotent: an already-correct zarr passes
    # through untouched and prints nothing.
    videos = OC.to_model_space(videos, where=f'{__name__}:videos')
    videos = OC.pool_source(videos, where='organoid_rollout')      # no-op unless DEVO_SRC_POOL_K is set
    print(f"  rollout chain T={len(days)} days: {days}", flush=True)

    sampler_seed()
    generated = sample_utils.sample_sequence(
        model=model,
        start_scvideo=videos[:, 0, :], start_stage=stages[:, 0, :], start_stage_u=stage_us[:, 0, :],
        start_frame=frames[:, 0], start_species=species[:, 0, :], start_growthfactor=gfs[:, 0, :],
        start_disease=diseases[:, 0, :], start_drug=drugs[:, 0, :],
        to_generate_frame=frames[:, 1:], to_generate_stage=stages[:, 1:, :],
        to_generate_stage_u=stage_us[:, 1:, :], to_generate_species=species[:, 1:, :],
        to_generate_growthfactor=gfs[:, 1:, :], to_generate_disease=diseases[:, 1:, :],
        to_generate_drug=drugs[:, 1:, :],
        diffusion=diffusion, num_steps=1000, use_ddim=True,
    )
    gen = generated.detach().cpu().numpy()          # [B, T or T-1, G]
    skip = len(days) - gen.shape[1]                 # 0 if includes frame0, else 1
    heldsrc = {d1: d0 for d0, d1 in MZ.heldout_pairs(args.organ)}   # held-out day -> preceding train day
    os.makedirs(PRED_DIR, exist_ok=True)
    for p, d in enumerate(days):
        if d in heldsrc:
            idx = p - skip
            if idx < 0:
                continue
            pred = gen[:, idx, :]
            d0 = heldsrc[d]
            out = f"{PRED_DIR}/pred_{args.model_name}_{args.organ}_d{d0}_d{d}_{args.cond_mode}.npy"
            np.save(out, pred)
            print(f"  saved rollout {os.path.basename(out)} (chain pos {p}) shape={pred.shape}", flush=True)
    # Save the full chain, one file per generated day.
    if os.environ.get("ORG_ROLLOUT_SAVE_ALL", "1") == "1":
        cdir = f"{PRED_DIR}/chain"
        os.makedirs(cdir, exist_ok=True)
        n_all = 0
        for p, d in enumerate(days):
            idx = p - skip
            if idx < 0:
                continue
            _sfx = f"_from{_sd}" if _sd is not None else ""
            np.save(f"{cdir}/chain_{args.model_name}_{args.organ}_d{d}_{args.cond_mode}{_sfx}.npy",
                    gen[:, idx, :])
            n_all += 1
        print(f"  saved FULL chain: {n_all} of {len(days)} days -> {cdir}", flush=True)
    print(f"ORGANOID_ROLLOUT_DONE {args.model_name} {args.organ}")


if __name__ == "__main__":
    main()
