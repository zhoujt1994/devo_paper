#!/usr/bin/env python
"""Train one Devo model of the organoid and disease analyses (step 2 of methods/3_02_organoid_benchmark_devo.md, step 4 of methods/3_05_glioblastoma_organoids.md, step 2 of methods/3_07_asd_developmental_delay.md and steps 3 and 5 of methods/3_08_asd_token_effect.md).

This file is the training script of the embryo pipeline (pipeline/embryo/training/train_otv4_ar.py; both come from the same
original script) with the data options of this group in place of the embryo data options. Nothing else differs: the same
argument dictionary, the same call of devo.train_utils.TrainLoop, the same resume rule (if <name>/model_step*.pt exists the run
resumes from the latest one, and the seed is offset by the resume step).

Called by train_organoid_arm.sh, which sets the environment variables of the run.

Data options (--data):
  organoid_fold<k>     k = 1..5. Within-study OT builds (step 3 of methods/3_01_organoid_atlases_and_trajectories.md) of the 20 studies that are not in fold k (16 studies of the other
                       folds and the 4 train-only studies of modules/organoid_common.py). Weight of a study = its number of
                       training days / total. No embryo data.
  organoid_allstudy    Within-study OT builds of the brain studies of the registry, without the studies named in
                       DEVO_ALLSTUDY_HOLDOUT; weights proportional to the number of days, total 0.80; plus the embryo zarrs of
                       human, mouse and zebrafish (0.0667, 0.0667, 0.0666).
  schwarz2_wt          mouse cortex wild-type trajectories (schwarz_time.zarr) 1.0
  schwarz2_xsp         schwarz_time.zarr 0.5 + human ASD pairs (schwarz2_humanASD.zarr) 0.5
  schwarz2_xsp<TAG>    TAG = SCZ, PTHS, SHAM: schwarz_time.zarr 0.5 + schwarz2_human<TAG>.zarr 0.5
  The schwarz2 options check that every zarr is on the scale of the model (expm1 row sum 10,000).

Input   the zarrs above: $DEVO_PAPER_WORK/organoid_disease/ksweep/datasets_ksweep_hvg/ (variable DEVO_KSWEEP_DIR),
        $DEVO_PAPER_WORK/organoid_disease/schwarz2026/zarr/ (variable SCHWARZ_ZARR_DIR), $DEVO_PAPER_WORK/embryo/zarr/;
        the embedding and stage tables that the launcher points to; the Devo package on PYTHONPATH
Output  <current directory>/<name>/model_step<NNNNNN>.pt (and the EMA copy and the logs that the package writes);
        the launcher runs in $DEVO_PAPER_WORK/organoid_disease/checkpoints
"""

import os
import sys
import glob
import argparse
from pathlib import Path

os.environ["TORCH_NCCL_BLOCKING_WAIT"] = "1"
os.environ["NCCL_ASYNC_ERROR_HANDLING"] = "1"
os.environ["NCCL_DEBUG"] = "INFO"
os.environ["NCCL_TIMEOUT"] = "180"

import torch
torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True

from accelerate import Accelerator
from accelerate.utils import DistributedDataParallelKwargs
from datetime import datetime
from devo.script_util import get_default_args
from devo.helper import resample, logger, dist_util
from devo.helper.resample import create_named_schedule_sampler
from devo.diffusion import create_diffusion
from devo.train_utils import TrainLoop
from devo.model import get_models


sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "code"))
from common.paths import WORK

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "modules"))
import organoid_common as _OC

OTV4_ALLTIME_DATA_DIR = str(WORK / "embryo" / "zarr")                                   # embryo trajectories (embryo pipeline)
SCHWARZ_ZARR_DIR = os.environ.get("SCHWARZ_ZARR_DIR", str(WORK / "organoid_disease" / "schwarz2026" / "zarr"))

TOTAL_STEPS = 30000


def _ksweep_dir():
    """Folder of the within-study OT builds (step 3 of methods/3_01_organoid_atlases_and_trajectories.md). The models of the paper use the builds of the HVG coupling space."""
    sp = os.environ.get("DEVO_ORG_COUPLING_SPACE", "hvg").strip()
    if sp != "hvg":
        raise ValueError(f"DEVO_ORG_COUPLING_SPACE must be hvg, got {sp!r}")
    return os.environ.get("DEVO_KSWEEP_DIR", "").strip() or str(_OC.KSWEEP_DIR)


# data option -> human pair zarr that is mixed with the mouse wild-type trajectories (None: wild type only)
SCHWARZ2_ARMS = {"schwarz2_wt": None, "schwarz2_xsp": "ASD",
                 "schwarz2_xspSCZ": "SCZ", "schwarz2_xspPTHS": "PTHS", "schwarz2_xspSHAM": "SHAM"}
DATA_CHOICES = [f"organoid_fold{k}" for k in range(1, 6)] + ["organoid_allstudy"] + list(SCHWARZ2_ARMS)


def find_latest_checkpoint(output_dir):
    step_files = glob.glob(os.path.join(output_dir, "model_step*.pt"))
    best_step, best_file = 0, None
    for f in step_files:
        try:
            s = int(os.path.basename(f).replace("model_step", "").replace(".pt", ""))
            if s > best_step:
                best_step, best_file = s, f
        except ValueError:
            continue
    if best_file:
        return best_file, best_step
    # Fallback to rolling model.pt (step unknown)
    rolling = os.path.join(output_dir, "model.pt")
    if os.path.exists(rolling):
        return rolling, 0
    return None, 0


def get_data_paths(data_variant):
    """Dictionary {zarr path: mixing weight} of one data option (see the header)."""
    if data_variant == "organoid_allstudy":
        _ks = _ksweep_dir()
        _an = OTV4_ALLTIME_DATA_DIR
        # Studies whose within-study OT build exists are added to the registry here (not at import).
        _merged = _OC.merge_pending_ot()
        _keep = [k for k, v in _OC.KSWEEP_STUDIES.items() if v.get("organ") == "brain"]
        # DEVO_ALLSTUDY_HOLDOUT: studies kept out of training.
        _hold = [x for x in os.environ.get("DEVO_ALLSTUDY_HOLDOUT", "").split(",") if x.strip()]
        if _hold:
            _bad = [h for h in _hold if h not in _keep]
            if _bad:
                raise ValueError(f"DEVO_ALLSTUDY_HOLDOUT names studies that are not in training: "
                                 f"{_bad}; available: {sorted(_keep)}")
            _keep = [k for k in _keep if k not in _hold]
            print(f"  [data] HELD OUT for checkpoint selection: {_hold}", flush=True)
        print(f"  [data] brain studies with per-study OT: {len(_keep)} "
              f"({len(_merged)} promoted from pending)", flush=True)
        _n = {k: len(_OC.KSWEEP_STUDIES[k]["days"]) for k in _keep}
        _z = {k: f"{_ks}/devo_organoid_{k}_ot_alltime_data.zarr" for k in _keep}
        _missing = [k for k, z in _z.items() if not os.path.exists(z)]
        if _missing:
            raise FileNotFoundError(f"{data_variant}: no OT build for {_missing}")
        _tot = sum(_n.values())
        # weight by chain length (number of days)
        paths = {_z[k]: round(0.80 * _n[k] / _tot, 4) for k in _z}
        paths[f"{_an}/devo_human_ot_alltime_data.zarr"] = 0.0667
        paths[f"{_an}/devo_mouse_ot_alltime_data.zarr"] = 0.0667
        paths[f"{_an}/devo_zebrafish_ot_alltime_data.zarr"] = 0.0666
        return paths
    elif data_variant.startswith("organoid_fold"):
        # Five-fold benchmark: organoid data only, every within-study build except the held-out fold.
        # Weights proportional to chain length (days), normalised to 1.
        _k = int(data_variant[len("organoid_fold"):])
        _held = _OC.ORGANOID_FOLDS[_k]
        _ks = _ksweep_dir()
        _OC.merge_pending_ot(_ks)
        _all = [s for f in _OC.ORGANOID_FOLDS.values() for s in f] + list(_OC.ORGANOID_FOLD_TRAIN_ONLY)
        assert len(set(_all)) == len(_all), "a study is in two folds"
        _keep = [s for s in _all if s not in _held]
        _z = {s: f"{_ks}/devo_organoid_{s}_ot_alltime_data.zarr" for s in _keep}
        _missing = [s for s, z in _z.items() if not os.path.exists(z)]
        if _missing:
            raise FileNotFoundError(f"{data_variant}: no OT build for {_missing}")
        _n = {s: len(_OC.ORGANOID_CONFIG[s]["training_days"]) for s in _keep}
        _tot = sum(_n.values())
        print(f"  [data] organoid fold {_k}: held out {_held}; training on {len(_keep)} studies", flush=True)
        return {_z[s]: round(_n[s] / _tot, 4) for s in _keep}
    elif data_variant in SCHWARZ2_ARMS:
        _ds = SCHWARZ_ZARR_DIR
        _tag = SCHWARZ2_ARMS[data_variant]
        if _tag is None:
            out = {f"{_ds}/schwarz_time.zarr": 1.0}
        else:
            out = {f"{_ds}/schwarz_time.zarr": 0.5, f"{_ds}/schwarz2_human{_tag}.zarr": 0.5}
        import zarr as _zarr, numpy as _np
        for _p in out:
            if not os.path.isdir(_p):
                raise FileNotFoundError(f"{_p} missing (step 4 of methods/3_06_asd_mouse_cortex_data.md and step 2 of methods/3_08_asd_token_effect.md)")
            _v = _zarr.open_group(_p, mode="r")["video"]
            _rs = _np.expm1(_np.asarray(_v[:64]).astype(_np.float64).reshape(-1, _v.shape[-1])).sum(1)
            if not _np.allclose(_rs, 1e4, rtol=1e-2):
                raise ValueError(f"{_p} is not in model space: expm1 row sum {_rs.min():.0f}-{_rs.max():.0f}")
        _st = {"schwarz2_wt": ("wtonly", "none"), "schwarz2_xsp": ()}.get(data_variant, ("xdis", _tag))
        print(f"  [data] {data_variant}: mutants trained at {_st}; " + ", ".join(f"{os.path.basename(k)} {v}" for k, v in out.items()) + "; scale guard passed", flush=True)
        return out
    raise ValueError(f"unknown data_variant: {data_variant}")


def run_training(args):
    ddp_kwargs = DistributedDataParallelKwargs(find_unused_parameters=False)
    accelerator = Accelerator(kwargs_handlers=[ddp_kwargs], split_batches=True)
    logger.configure(dir=args["logger_dir"])
    # Reproducible runs: seed python/numpy/torch/cuda. device_specific=True gives each
    # DDP rank its own offset so the split dataloader isn't rank-correlated. No-op when
    # --seed is unset (legacy non-deterministic behavior). Placed AFTER logger.configure
    # so the log call has a configured logger.
    if args.get("seed") is not None:
        from accelerate.utils import set_seed
        # The seed is offset by the resume step. The sequence of zarr picks of the data loader is seeded from here; without the
        # offset a resumed run would replay the sequence from step 0. An uninterrupted run (resume step 0) is unchanged.
        set_seed(int(args["seed"]) + int(args.get("_resume_step", 0) or 0), device_specific=True)
        logger.log(f"seed set to {args['seed']} (device_specific)")
    logger.log("creating model and diffusion...")
    start_time = datetime.now()
    logger.log(f"**********training started at {start_time} **********")
    logger.log(f"source_cond_mode={args['source_cond_mode']}  "
               f"residual_target={args['residual_target']}  "
               f"lambda_contrastive={args['lambda_contrastive']}  "
               f"contrastive_tau={args['contrastive_tau']}")
    logger.log(f"LLM: {'Llama' if args.get('llama') else 'GPT'}")

    if args.get("resume_model"):
        logger.log(f"Resuming from: {args['resume_model']} (step {args.get('_resume_step', 0)})")

    for stage_idx, mixing_ratio_ in enumerate(args["mixing_ratio"]):
        logger.log(f"\n=== Stage {stage_idx+1} | Mixing: {mixing_ratio_} ===")
        model = get_models(args)
        total_params = sum(p.numel() for p in model.parameters())
        if accelerator.is_main_process:
            logger.log(f"Total Parameters: {total_params:,}")

        # Pass flow_matching ONLY when requested, so runs on the stock devo
        # (whose create_diffusion has no such param) are unaffected.
        _fm_kw = {"flow_matching": True} if args.get("flow_matching", False) else {}
        diffusion = create_diffusion(
            timestep_respacing="",
            residual_target=args["residual_target"],
            learn_sigma=args["learn_sigma"],
            residual_scale=args.get("residual_scale", 1.0),
            **_fm_kw,
        )
        schedule_sampler = create_named_schedule_sampler(args["schedule_sampler"], diffusion)
        logger.log("creating data loader...")

        # Pass shuffle_targets_within_ct ONLY when set, so runs on the stock devo
        # (whose TrainLoop lacks the param) are unaffected. Needs the ctdist build.
        _stwct_kw = ({"shuffle_targets_within_ct": True}
                     if args.get("shuffle_targets_within_ct", False) else {})
        # New FM-copy-only params: pass ONLY when set, so runs on the stock devo
        # (whose TrainLoop lacks these kwargs) are unaffected.
        _fmaux_kw = {}
        if args.get("lambda_contrastive_src", 0.0):
            _fmaux_kw["lambda_contrastive_src"] = args["lambda_contrastive_src"]
            _fmaux_kw["contrastive_src_tau"] = args.get("contrastive_src_tau", 1.0)
        if args.get("scheduled_sampling", False):
            _fmaux_kw["scheduled_sampling"] = True
            if args.get("ss_repredict_source", False):
                _fmaux_kw["ss_repredict_source"] = True
        if args.get("recursive_unroll_depth", 0):
            _fmaux_kw["recursive_unroll_depth"] = args["recursive_unroll_depth"]
            _fmaux_kw["recursive_unroll_steps"] = args.get("recursive_unroll_steps", 8)
            _fmaux_kw["recursive_unroll_prob"]  = args.get("recursive_unroll_prob", 1.0)
        if args.get("dt_short_bias", 1.0) != 1.0:
            _fmaux_kw["dt_short_bias"] = args["dt_short_bias"]
        train_ = TrainLoop(
            **_stwct_kw,
            **_fmaux_kw,
            model=model, diffusion=diffusion, data_dir=args["data_dir"],
            batch_size=args["batch_size"], microbatch=args["microbatch"],
            lr=args["lr"], ema_rate=args["ema_rate"],
            log_interval=args["log_interval"], save_interval=args["save_interval"],
            resume_checkpoint=args["resume_checkpoint"],
            resume_model=args["resume_model"],
            use_fp16=args["use_fp16"], fp16_scale_growth=args["fp16_scale_growth"],
            schedule_sampler=schedule_sampler, weight_decay=args["weight_decay"],
            lr_anneal_steps=int(args["lr_anneal_steps"]),
            accelerator=accelerator, finetune=True,
            mixing_ratio=mixing_ratio_, max_len=args["max_len"],
            tahoe=args.get("tahoe", False), llama=args.get("llama", True),
            llm_model=args.get("llm_model", "Bio-Medical-Llama-3-8B"),
            lambda_contrastive=args["lambda_contrastive"],
            contrastive_tau=args["contrastive_tau"],
            lambda_cluster_mmd=args.get("lambda_cluster_mmd", 0.0),
            cluster_mmd_k=args.get("cluster_mmd_k", 20),
            cluster_mmd_xbatch=args.get("cluster_mmd_xbatch", False),
            cluster_mmd_bank_size=args.get("cluster_mmd_bank_size", 256),
            random_frame_pairs=args.get("random_frame_pairs", False),
            lambda_moment=args.get("lambda_moment", 0.0),
            shuffle_targets=args.get("shuffle_targets", False),
            lambda_xcell_mmd=args.get("lambda_xcell_mmd", 0.0),
            lambda_xcell_pseudobulk=args.get("lambda_xcell_pseudobulk", 0.0),
            lambda_xcell_magnitude=args.get("lambda_xcell_magnitude", 0.0),
            lambda_xcell_ccc=args.get("lambda_xcell_ccc", 0.0),
            xcell_min_cells=args.get("xcell_min_cells", 20),
            xcell_max_cells_per_bucket=args.get("xcell_max_cells_per_bucket", 256),
            lambda_diffusion=args.get("lambda_diffusion", 1.0),
            lambda_zinb=args.get("lambda_zinb", 0.0),
            p_source_drop=args.get("p_source_drop", 0.0),
            p_source_drop_known=args.get("p_source_drop_known", 0.0),
        )
        train_.run_loop()

    end_time = datetime.now()
    logger.log(f"Training done: {start_time} → {end_time} "
               f"({(end_time - start_time).seconds / 60:.1f} min)")
    return train_.loss_list


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--name", required=True, help="Run name; the output folder")
    parser.add_argument("--llama", type=str, default="false")
    parser.add_argument("--data", type=str, required=True,
                        choices=DATA_CHOICES,
                        help="Training data variant.")
    parser.add_argument("--steps", type=int, default=TOTAL_STEPS)
    parser.add_argument("--lr_anneal_steps", type=int, default=None,
                        help="Horizon for the linear LR anneal, lr*(1 - (step+resume)/horizon). "
                             "Defaults to --steps, which for a FINETUNE resuming at N means the "
                             "run starts at frac_done=N/steps and never reaches its nominal lr. "
                             "Set to the finetune's OWN length to give it a full anneal.")
    parser.add_argument("--source_cond_mode", type=str, default="isolated",
                        choices=["legacy", "isolated", "film", "adaln"])
    parser.add_argument("--residual_target", type=str, default="false",
                        help="If true, diffusion predicts (target - source) instead of target.")
    parser.add_argument("--delta_u_cond", type=str, default="false",
                        help="If true, model gets Δu = u_target - u_source as a "
                             "Fourier-feature signal added to the target conditioning. "
                             "Zero-init projection so off and on are identical at step 0.")
    parser.add_argument("--random_frame_pairs", type=str, default="false",
                        help="If true, sample random (i, j) pairs with j > i from "
                             "each 13-frame trajectory instead of all adjacent pairs. "
                             "Disables scheduled-sampling rollout (it assumes adjacency).")
    parser.add_argument("--shuffle_targets_within_ct", type=str, default="false",
                        help="If true, supervise each source cell toward a RANDOM target "
                             "of the same source-CT (per-source-CT distribution objective; "
                             "removes noisy single-OT-pairing). Requires the ctdist devo build.")
    parser.add_argument("--flow_matching", type=str, default="false",
                        help="If true, train with conditional flow matching (predict "
                             "velocity of a noise->target linear interpolant) instead of "
                             "eps-diffusion. Requires the flow-matching devo build (PYTHONPATH).")
    parser.add_argument("--learn_sigma", type=str, default="true",
                        help="If true (default), diffusion predicts variance σ² alongside ε "
                             "and uses VB loss. Set false for residual-target runs — the "
                             "VB term is unstable in residual space (variance ≈ 2x normal).")
    parser.add_argument("--residual_scale", type=float, default=1.0,
                        help="Divide residual by this before noising and multiply back at "
                             "sampling time. 1.0 = no rescaling. Empirical std of residual "
                             "for random pairs is ~1.33; for adjacent pairs ~1.17.")
    parser.add_argument("--lambda_contrastive", type=float, default=0.05)
    parser.add_argument("--contrastive_tau", type=float, default=1.0)
    parser.add_argument("--lambda_contrastive_src", type=float, default=0.0,
                        help="Source-anchored contrastive (InfoNCE pred vs its own "
                             "source expr, input_layer embedding). Attacks srcCT_gap~0.")
    parser.add_argument("--contrastive_src_tau", type=float, default=1.0)
    parser.add_argument("--scheduled_sampling", type=str, default="false",
                        help="Opt-in scheduled sampling (ramps rollout-as-source). "
                             "Classic adjacency mode requires --random_frame_pairs false; "
                             "FM-native under flow_matching.")
    parser.add_argument("--ss_repredict_source", type=str, default="false",
                        help="Scheduled-sampling REPREDICT variant: re-predict each pair's own "
                             "source frame i from an earlier frame i'<i and substitute it. Lets "
                             "scheduled sampling COEXIST with --random_frame_pairs true. "
                             "Only active with --scheduled_sampling true + --random_frame_pairs true.")
    parser.add_argument("--recursive_unroll_depth", type=int, default=0,
                        help="REAL autoregressive: regenerate each pair's source by chaining this "
                             "many TRUE generations (compounding drift) from frame i-depth, then "
                             "train the i->j velocity on it. 0=off. Needs --flow_matching true "
                             "--random_frame_pairs true.")
    parser.add_argument("--recursive_unroll_steps", type=int, default=8,
                        help="ODE Euler steps per recursive generation step.")
    parser.add_argument("--recursive_unroll_prob", type=float, default=1.0,
                        help="Per-batch probability of applying recursive unroll.")
    parser.add_argument("--dt_short_bias", type=float, default=1.0,
                        help="Random-pair Δt skew: >1 upweights SHORT gaps (more adjacent-like) "
                             "while keeping the long tail. 1.0=uniform.")
    parser.add_argument("--lambda_cluster_mmd", type=float, default=0.0,
                        help="Weight on per-source-cluster MMD (energy distance) loss. "
                             "Set >0 to enable conditional-distribution matching. "
                             "Usually combined with lambda_contrastive=0.")
    parser.add_argument("--cluster_mmd_k", type=int, default=20)
    parser.add_argument("--cluster_mmd_xbatch", type=str, default="false",
                        help="CROSS-BATCH per-source-CT cluster-MMD: keep a per-CT "
                             "FIFO memory bank of raw real target cells so rare CTs "
                             "(of 87 imbalanced source CTs) get a stable real reference "
                             "every step instead of being dropped by the per-batch "
                             "MIN_CELLS=20 threshold. Default false = original per-batch path.")
    parser.add_argument("--cluster_mmd_bank_size", type=int, default=256,
                        help="Per-CT FIFO bank capacity (raw real target cells) for "
                             "--cluster_mmd_xbatch true. Default 256.")
    parser.add_argument("--lambda_moment", type=float, default=0.0,
                        help="Weight on per-gene moment-matching auxiliary loss "
                             "(matches per-gene mean+std of pred_x_start to GT batch's). "
                             "Targets the per-gene scale gap that post-hoc calibration "
                             "fixes. Try 1.0 first; if dominates MSE, dial to 0.1-0.3.")
    parser.add_argument("--learn_sigma_bio", type=str, default="false",
                        help="If true, add a learned per-gene log-variance "
                             "parameter (σ_bio, size num_gene) and switch the "
                             "diffusion MSE from uniform-per-gene ε-space to an "
                             "x_start-space heteroscedastic Gaussian NLL. The "
                             "moment-match term, if active, also gets weighted "
                             "by 1/σ_bio[g]². Init at log σ²=0 → unit weight at "
                             "step 0. Replaces the fixed-weight reweighting "
                             "approach by letting the model discover per-gene "
                             "weights from training residuals.")
    parser.add_argument("--sigma_bio_mode", type=str, default="global",
                        choices=["global", "per_stage", "per_cell"],
                        help="How σ_bio is conditioned. 'global': single nn.Parameter[G]. "
                             "'per_stage': global base + Linear(stage_emb→G) on TARGET stage. "
                             "'per_cell':  global base + Linear(hidden→G) on TARGET hidden state. "
                             "Per-stage / per-cell heads are zero-init so step-0 behavior "
                             "matches global. Conditional modes only matter when "
                             "--learn_sigma_bio true.")
    parser.add_argument("--shuffle_targets", type=str, default="false",
                        help="If true, break per-cell OT pairing within each batch: "
                             "each source cell at stage T is paired with a random target "
                             "cell at the same stage from a different trajectory. "
                             "Diagnostic for whether OT pair quality is hurting more than "
                             "the per-cell signal helps. Stage conditioning is unchanged.")
    # X-Cell-style population loss (Skinnider et al). Set-level supervision
    # that targets distribution match instead of per-cell L2 — robust to OT
    # pair noise and to gensrc-replaced source inputs.
    parser.add_argument("--lambda_xcell_mmd", type=float, default=0.0,
                        help="Energy-distance MMD per target stage. Suggest 1.0.")
    parser.add_argument("--lambda_xcell_pseudobulk", type=float, default=0.0,
                        help="Per-(i,j)-pair MSE on Δμ = mean(target)-mean(source). Suggest 1.0.")
    parser.add_argument("--lambda_xcell_magnitude", type=float, default=0.0,
                        help="Per-(i,j)-pair (1 - ||Δμ̂||/||Δμ||)² magnitude penalty. Suggest 0.5.")
    parser.add_argument("--lambda_xcell_ccc", type=float, default=0.0,
                        help="Global per-gene concordance loss (1 - mean CCC). Suggest 1.0.")
    parser.add_argument("--xcell_min_cells", type=int, default=20,
                        help="Minimum cells per bucket for X-Cell loss to count it.")
    parser.add_argument("--xcell_max_cells_per_bucket", type=int, default=256,
                        help="Cap bucket size for MMD memory; subsamples uniformly.")
    parser.add_argument("--batch_size", type=int, default=512,
                        help="Per-step batch size. Bump for T=2 runs to "
                             "match T=13's data-per-step (B=6144 ~ T=13's "
                             "512×12 transitions/step).")
    parser.add_argument("--lambda_diffusion", type=float, default=1.0,
                        help="Scale on per-cell ε-MSE+VB term. Default 1.0 keeps legacy. "
                             "Set 0.0 to disable ε-MSE (pure set-level X-Cell training); "
                             "the denoising chain still trains via X-Cell→ddim_sample→ε.")
    parser.add_argument("--lambda_zinb", type=float, default=0.0,
                        help="Weight on ZINB NLL auxiliary loss. Requires --data rawcount. "
                             "Default 0.0 disables. Suggested 0.1 to keep ε-head anchored.")
    parser.add_argument("--p_source_drop", type=float, default=0.0,
                        help="CFG source-dropout prob: fraction of source frames replaced by the "
                             "learned null-source token, so the model learns label-only generation. "
                             "0.0 disables. Suggested ~0.4 (+ half_half gf-dropout = dual conditioning).")
    parser.add_argument("--p_source_drop_known", type=float, default=0.0,
                        help="Source-dropout prob applied ONLY to rows whose target carries a "
                             "real cell-type label (gf != 'unknown'). Unlike --p_source_drop it "
                             "never strips the source from gf='unknown' rows, where the source is "
                             "the only conditioning and dropping it yields pure unconditional "
                             "noise instead of a label->expression lesson. 0.0 disables.")
    parser.add_argument("--lr", type=float, default=1e-4,
                        help="Initial learning rate. Use 5e-5 for residual_target to avoid divergence.")
    parser.add_argument("--seed", type=int, default=None,
                        help="Random seed for reproducible runs (seeds python/numpy/torch/cuda "
                             "via accelerate.set_seed). Default None = non-deterministic (legacy).")
    parser.add_argument("--max_len", type=int, default=None,
                        help="Override the trajectory pad length. Default = per-data-variant. "
                             "Set to the ACTUAL max real-frame count (e.g. 42 for organoid "
                             "train-only brain) to avoid padding-frame compute (the pair sampler "
                             "makes max_len-1 pairs/traj regardless of real frames).")
    parser.add_argument("--save_interval", type=float, default=5e3,
                        help="Checkpoint save interval (steps).")
    parser.add_argument("--gene_size", type=int, default=1925,
                        help="Input feature dimension. 1925 for raw genes, "
                             "200 for PCA, etc. Must match zarr video dim.")
    cli_args = parser.parse_args()

    use_llama = cli_args.llama.lower() == "true"
    use_residual = cli_args.residual_target.lower() == "true"
    use_delta_u = cli_args.delta_u_cond.lower() == "true"
    use_random_pairs = cli_args.random_frame_pairs.lower() == "true"
    use_flow_matching = cli_args.flow_matching.lower() == "true"
    use_learn_sigma = cli_args.learn_sigma.lower() == "true"
    use_sigma_bio = cli_args.learn_sigma_bio.lower() == "true"
    use_shuffle_targets = cli_args.shuffle_targets.lower() == "true"
    use_shuffle_targets_within_ct = cli_args.shuffle_targets_within_ct.lower() == "true"
    use_scheduled_sampling = cli_args.scheduled_sampling.lower() == "true"
    use_ss_repredict_source = cli_args.ss_repredict_source.lower() == "true"
    use_cluster_mmd_xbatch = cli_args.cluster_mmd_xbatch.lower() == "true"
    recursive_unroll_depth = int(cli_args.recursive_unroll_depth)
    output_dir = cli_args.name
    os.makedirs(output_dir, exist_ok=True)

    resume_model, resume_step = find_latest_checkpoint(output_dir)
    if resume_model and resume_step > 0:
        print(f"Auto-resuming from {resume_model} at step {resume_step}")
        if cli_args.steps - resume_step <= 0:
            print(f"Already completed {resume_step}/{cli_args.steps}. Done.")
            sys.exit(0)
    else:
        resume_step = 0

    train_data = get_data_paths(cli_args.data)

    for path in train_data:
        if not os.path.exists(path):
            print(f"ERROR: Training data not found: {path}")
            sys.exit(1)

    args = get_default_args()
    args.update({
        "logger_dir": output_dir,
        "resume_model": resume_model,
        "resume_checkpoint": output_dir,
        "lr_anneal_steps": (cli_args.lr_anneal_steps
                            if cli_args.lr_anneal_steps else cli_args.steps),
        "batch_size": cli_args.batch_size,
        "log_interval": 1e2,
        "save_interval": cli_args.save_interval,
        "learn_sigma": use_learn_sigma,
        "gene_size": cli_args.gene_size,
        "lr": cli_args.lr,
        "num_heads": 8,
        "max_len": (cli_args.max_len if cli_args.max_len is not None
                    else 13),                      # default of the original script for these data options; the launcher
                                                   # sets DEVO_DYNAMIC_MAXLEN=1 for the organoid options (each batch is
                                                   # padded to its own length)
        "mixing_ratio": [train_data],
        "tahoe": False,
        "llama": use_llama,
        "llm_model": "Bio-Medical-Llama-3-8B" if use_llama else "GPT",
        # Fix-phase args
        "source_cond_mode":    cli_args.source_cond_mode,
        "residual_target":     use_residual,
        "delta_u_cond":        use_delta_u,
        "random_frame_pairs":  use_random_pairs,
        "flow_matching":       use_flow_matching,
        "residual_scale":      cli_args.residual_scale,
        # When residual_target is on, give the noisy frame its own input
        # projection — earlier shared-projection runs got stuck at MSE~2.0.
        "residual_input_split": use_residual,
        "lambda_contrastive":  cli_args.lambda_contrastive,
        "contrastive_tau":     cli_args.contrastive_tau,
        "lambda_contrastive_src": cli_args.lambda_contrastive_src,
        "contrastive_src_tau":    cli_args.contrastive_src_tau,
        "scheduled_sampling":     use_scheduled_sampling,
        "ss_repredict_source":    use_ss_repredict_source,
        "recursive_unroll_depth": recursive_unroll_depth,
        "recursive_unroll_steps": int(cli_args.recursive_unroll_steps),
        "recursive_unroll_prob":  float(cli_args.recursive_unroll_prob),
        "dt_short_bias":          float(cli_args.dt_short_bias),
        "lambda_cluster_mmd":  cli_args.lambda_cluster_mmd,
        "cluster_mmd_k":       cli_args.cluster_mmd_k,
        "cluster_mmd_xbatch":  use_cluster_mmd_xbatch,
        "cluster_mmd_bank_size": cli_args.cluster_mmd_bank_size,
        "lambda_moment":       cli_args.lambda_moment,
        "learn_sigma_bio":     use_sigma_bio,
        "sigma_bio_mode":      cli_args.sigma_bio_mode,
        "shuffle_targets":     use_shuffle_targets,
        "shuffle_targets_within_ct": use_shuffle_targets_within_ct,
        "lambda_xcell_mmd":        cli_args.lambda_xcell_mmd,
        "lambda_xcell_pseudobulk": cli_args.lambda_xcell_pseudobulk,
        "lambda_xcell_magnitude":  cli_args.lambda_xcell_magnitude,
        "lambda_xcell_ccc":        cli_args.lambda_xcell_ccc,
        "xcell_min_cells":         cli_args.xcell_min_cells,
        "xcell_max_cells_per_bucket": cli_args.xcell_max_cells_per_bucket,
        "lambda_diffusion":        cli_args.lambda_diffusion,
        "lambda_zinb":             cli_args.lambda_zinb,
        "p_source_drop":           cli_args.p_source_drop,
        "p_source_drop_known":     cli_args.p_source_drop_known,
        "seed":                cli_args.seed,
        "_resume_step":        resume_step,
    })

    print(f"=== Source-conditioning fix retrain: {cli_args.name} ===")
    print(f"  source_cond_mode: {cli_args.source_cond_mode}  residual_target: {use_residual}  "
          f"delta_u_cond: {use_delta_u}  residual_input_split: {use_residual}  "
          f"random_frame_pairs: {use_random_pairs}  learn_sigma: {use_learn_sigma}")
    print(f"  DEVO_STAGE_U_PATH: {os.environ.get('DEVO_STAGE_U_PATH', '(default)')}")
    print(f"  lambda_contrastive: {cli_args.lambda_contrastive}  tau: {cli_args.contrastive_tau}")
    print(f"  X-Cell weights: mmd={cli_args.lambda_xcell_mmd} "
          f"pseudobulk={cli_args.lambda_xcell_pseudobulk} "
          f"magnitude={cli_args.lambda_xcell_magnitude} "
          f"ccc={cli_args.lambda_xcell_ccc}")
    print(f"  Llama: {use_llama}  Data: {cli_args.data}")
    print(f"  Resume: step {resume_step}  Total steps: {cli_args.steps}")
    print(f"  Output: {output_dir}")

    run_training(args)
