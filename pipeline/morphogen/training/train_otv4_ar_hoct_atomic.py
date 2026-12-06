"""Training entry point of the Devo runs of the unseen-dose cases (called by training/run_devo_case.sh, step 4 of methods/4a_06_morphogen_heldout_dose.md).

Same as training/train_otv4_ar_hoct.py with two changes that concern checkpoint files only (model, data, loss and
schedule are unchanged):
  1. Atomic saves: TrainLoop.save is replaced by _atomic_save, which has the body of devo/train_utils.py
     TrainLoop.save (model.pt and model_stepN.pt, model_<rate>.pt and model_<rate>_stepN.pt, optN.pt, in that
     order), but writes each file to <name>.tmp, calls fsync and renames it.
  2. Loadable resume: find_latest_checkpoint takes the newest step whose model_stepN.pt, every
     model_<rate>_stepN.pt and optN.pt exist and can be loaded; an incomplete set is deleted and the next older
     step is tried.

Inputs and outputs: as training/train_otv4_ar_hoct.py.
"""
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1] / "lib"))
import mpaths as MP  # noqa: E402  (locations; also puts <repo>/code on sys.path)
import os
import sys
import glob
import argparse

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
import devo.train_utils as _TU


def _atomic_torch_save(obj, path):
    tmp = path + ".tmp"
    with open(tmp, "wb") as f:
        torch.save(obj, f)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def _atomic_save(self):
    """devo/train_utils.py TrainLoop.save, with atomic writes (see module docstring)."""
    assert os.environ.get("DEVO_INLINE_INFERENCE", "0") != "1", "inline inference not supported by _atomic_save"
    self.accelerator.wait_for_everyone()
    global_step = self.step + self.resume_step

    def save_checkpoint(rate, params):
        state_dict = (self.mp_trainer.master_params_to_state_dict(params) if self.mp_trainer
                      else self.model.state_dict())
        if self.accelerator.is_main_process:
            _TU.logger.log(f"saving model {rate} (atomic)...")
            os.makedirs(self.resume_checkpoint, exist_ok=True)
            if not rate:
                filepath = os.path.join(self.resume_checkpoint, "model.pt")
                step_filepath = os.path.join(self.resume_checkpoint, f"model_step{global_step:06d}.pt")
            else:
                filepath = os.path.join(self.resume_checkpoint, f"model_{rate}.pt")
                step_filepath = os.path.join(self.resume_checkpoint, f"model_{rate}_step{global_step:06d}.pt")
            _atomic_torch_save(state_dict, filepath)
            _atomic_torch_save(state_dict, step_filepath)

    save_checkpoint(0, self.mp_trainer.master_params if self.mp_trainer else self.model.parameters())
    for rate, params in zip(self.ema_rate, self.ema_params):
        save_checkpoint(rate, params)
    if not _TU.dist.is_available() or not _TU.dist.is_initialized() or _TU.dist.get_rank() == 0:
        _atomic_torch_save(self.opt.state_dict(),
                           os.path.join(_TU.get_blob_logdir(), f"opt{(self.step + self.resume_step):06d}.pt"))
    self.accelerator.wait_for_everyone()


TrainLoop.save = _atomic_save
from devo.model import get_models


TOTAL_STEPS = 30000


def _ckpt_loadable(path):
    try:
        torch.load(path, map_location="cpu", weights_only=False)
        return True
    except Exception as e:                       # truncated / corrupt file
        print(f"[resume] UNLOADABLE {path}: {type(e).__name__}: {e}", flush=True)
        return False


def find_latest_checkpoint(output_dir):
    import re
    steps = sorted({int(m.group(1)) for f in glob.glob(os.path.join(output_dir, "model_step*.pt"))
                    if (m := re.fullmatch(r"model_step(\d+)\.pt", os.path.basename(f)))}, reverse=True)
    ema_family = bool(glob.glob(os.path.join(output_dir, "model_*_step*.pt")))
    for s in steps:
        main = os.path.join(output_dir, f"model_step{s:06d}.pt")
        opt = os.path.join(output_dir, f"opt{s:06d}.pt")
        emas = glob.glob(os.path.join(output_dir, f"model_*_step{s:06d}.pt"))
        files = [main, opt] + emas
        ok = os.path.exists(opt) and (emas or not ema_family) and all(_ckpt_loadable(f) for f in files)
        if ok:
            print(f"[resume] step {s}: {len(files)} files present and loadable", flush=True)
            return main, s
        print(f"[resume] step {s} incomplete/unloadable (opt={os.path.exists(opt)}, ema={len(emas)}); "
              f"deleting its files and trying an older step", flush=True)
        for f in files:
            if os.path.exists(f):
                os.remove(f)
    return None, 0


def get_data_paths(data_variant):
    """Training zarr(s) and sampling weights. This copy keeps only the variant that the morphogen runs use
    (`--data morphogen1980_v3`); the other variants of the original entry point belong to other figures."""
    if data_variant == "morphogen1980_v3":
        # MORPHOGEN on the 1980-gene panel with the v3 split.
        # Three differences from `morphogen`:
        #   panel   1980 genes, not 1925. The first 1925 are filtered_genes.npy in order, so
        #           the checkpoint widened by expand_checkpoint_1980.py inherits them exactly.
        #           Pass --gene_size 1980.
        #   pairing frame 0 and frame 1 come from the SAME PLATE. The old build matched on
        #           final_clustering, which left a plate shift of 23 to 31 units sitting on
        #           top of a within-plate morphogen effect of 11 to 13.
        #   split   v3: CONTROL and every single-factor cocktail in train, the SHH+FGF8 block
        #           held out on purpose, plate p2 dropped because it has no control wells.
        #
        # NO 1% BRAIN-ORGANOID ANCHOR is mixed into the training data. Three reasons, in order of weight:
        #   1. The anchor zarr is 1925 genes wide and the model is now 1980, so it cannot be
        #      fed without either a loss mask (a change to the shared training loop in
        #      $DEVO_PKG) or zero-padding. Zero-padding is worse
        #      than dropping: it would teach the model that those 55 genes are 0 in organoid
        #      data, when the truth is that they were never measured there.
        #   2. The anchor's growth_factor field carries CELL TYPE NAMES, while the morphogen
        #      data's carries dose strings. Keeping the anchor keeps two
        #      incompatible vocabularies alive in one conditioning channel.
        #   3. The 2000-gene morphogen run (results_pt2000) also trained without an anchor, so
        #      dropping it keeps the new model comparable to the one being replaced.
        # The cost is that nothing protects the pretraining from being overwritten. That cost
        # is exactly what panel b measures, by comparing this model against Devo-scratch.
        # Set MORPH_ANCHOR=1 to put the 1% anchor back; it will fail until the loss mask
        # exists, which is the point of making it explicit rather than silent.
        _d = MP.DS + "/devo_pretraining_sets/morphogen_train_sets2_panel1980_v3.zarr"
        # DATA EFFICIENCY CURVE. MORPH_ZARR points this variant at a reduced
        # training set written by lib/subset_morphogen_zarr_v3.py, which
        # keeps N of the 54 treated cocktails and leaves the TEST zarr untouched. The test
        # it serves: Devo from scratch beat the pretrained arms at the full training set, so
        # the pretraining is not needed there, but pretraining normally pays off at the
        # small data end and that end had never been measured. Unset, nothing changes.
        _mz = os.environ.get("MORPH_ZARR", "")
        if _mz:
            if not os.path.isdir(_mz):
                raise FileNotFoundError(f"MORPH_ZARR={_mz} is not a directory")
            print(f"[morphogen1980_v3] REDUCED training set: {_mz}", flush=True)
            _d = _mz
        if os.environ.get("MORPH_ANCHOR", "0") == "1":
            raise ValueError("MORPH_ANCHOR is not used by the morphogen pipeline (the launchers unset it)")
        return {_d: 1.0}
    raise ValueError(f"data_variant {data_variant!r} is not part of the morphogen pipeline")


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
        set_seed(int(args["seed"]), device_specific=True)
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
    parser.add_argument("--name", required=True, help="Run name (e.g., gpt_random_rechunked_isofix)")
    parser.add_argument("--llama", type=str, default="false")
    parser.add_argument("--data", type=str, default="otv4",
                        choices=["ot_v3", "ot_moscot", "rechunked", "random", "tome_mouse", "tome_mouse_pairwise",
                                 "pca_pc", "pca_u", "pca_pc_tp", "pca_u_tp",
                                 "pca_pc_trainonly", "pca_u_trainonly",
                                 "scvi", "scvi_zinb", "rawcount",
                                 "otv4", "otv4_rawcount",
                                 "otv4_allunknown", "otv4_allunknown_rawcount",
                                 "otv4_fixed", "otv4_rawcount_fixed",
                                 "otv4_allunknown_fixed", "otv4_allunknown_rawcount_fixed",
                                 "otv4_alltime", "otv4_alltime_rawcount", "organoid_alltime",
                                 "organoid_brain_at", "organoid_all_at",
                                 "organoid_looat_brain", "organoid_looat_intestine",
                                 "organoid_looat_lung", "organoid_looat_pancreas",
                                 "morphogen", "morphogen1980_v3",
                                 "organoid_oneat_brain", "organoid_oneat_intestine",
                                 "organoid_oneat_lung", "organoid_oneat_pancreas",
                                 "disease_ot_s1", "disease_ot",
                                 "disease_ct_s1", "disease_ct"],
                        help="Training data variant. Default otv4.")
    parser.add_argument("--steps", type=int, default=TOTAL_STEPS)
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
                        help="Checkpoint save interval (steps). Lower it for short jobs.")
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
    output_dir = f"output_{cli_args.name}"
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
        "lr_anneal_steps": cli_args.steps,
        "batch_size": cli_args.batch_size,
        "log_interval": 1e2,
        "save_interval": cli_args.save_interval,
        "learn_sigma": use_learn_sigma,
        "gene_size": cli_args.gene_size,
        "lr": cli_args.lr,
        "num_heads": 8,
        "max_len": (cli_args.max_len if cli_args.max_len is not None
                    else 2 if cli_args.data in ("tome_mouse_pairwise", "pca_pc_tp", "pca_u_tp")
                    else 20 if cli_args.data in ("otv4_alltime", "otv4_alltime_rawcount")  # full chain: mouse T=20
                    else 62 if (cli_args.data in ("organoid_alltime", "organoid_brain_at", "organoid_all_at")
                                or cli_args.data.startswith("organoid_looat_")
                                or cli_args.data.startswith("organoid_oneat_")
                                or cli_args.data in ("morphogen", "morphogen1980_v3"))
                    # PLAN 260819 stage B: disease pairs are T=2 but the HNOCA anchor is long,
                    # so the cap must clear the anchor. Inert while DEVO_DYNAMIC_MAXLEN=1 (the
                    # default), which pads each batch to its OWN length and never truncates --
                    # each batch is a single zarr, so disease batches get 2 and HNOCA its own T.
                    else 62 if cli_args.data in ("disease_ot_s1", "disease_ot",
                                                 "disease_ct_s1", "disease_ct")
                    else 13),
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
