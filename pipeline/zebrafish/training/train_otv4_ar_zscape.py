"""
Step 2 of methods/4b_02_zebrafish_training_and_predictions.md (called by run_devo_train.sh). Training entry point of Devo for the zebrafish knockout benchmark.

This file is the training entry point of the embryo model with one added data variant, `--data zscape`: the training zarr
of one held-out set (ZSCAPE_ZARR, step 1 of methods/4b_02_zebrafish_training_and_predictions.md), alone (random initialization) or, with ZSCAPE_ANCHOR=1 (fine-tuning arms), mixed
0.80 / 0.20 with the three training zarrs of the embryo model (human 0.0667, mouse 0.0667, zebrafish 0.0666). Before training
it checks that every zarr is in model space (expm1 row sum 10,000). `zscape` also selects max_len 20, as for the embryo model.
The rest of the file is unchanged, so that the model, the losses and the arguments are those of the embryo model. Only
`--data zscape` is used by this group. The other data variants are kept so that the file stays a line-for-line copy; their
paths were redirected below $DEVO_PAPER_WORK (variable _W) or the Devo data folder (_DS) without being checked, and their
comments are those of the original apart from removed dates.

Arguments used by the paper (see run_devo_train.sh): --data zscape --flow_matching true --source_cond_mode isolated
--residual_target false --delta_u_cond true --lr 1e-4 --lambda_contrastive 0.0 --random_frame_pairs true --llama false
--lambda_moment 1.0 --steps 30000 --save_interval 3000 --seed <42|1|2>

Inputs:  ZSCAPE_ZARR; with ZSCAPE_ANCHOR=1 the folder ZSCAPE_ANCHOR_DIR (default $DEVO_PAPER_WORK/embryo/zarr)
         with devo_{human,mouse,zebrafish}_ot_alltime_data.zarr; the Devo package on PYTHONPATH; DEVO_* variables of the launcher
Outputs: output_<name>/ in the current directory: model_step<N>.pt, model.pt, progress.csv, log.txt
"""
import os
import sys
import glob
import argparse
import os as _os
_W = _os.environ.get("DEVO_PAPER_WORK", "work")                                   # root of the intermediate files
_DS = _os.environ.get("ZSCAPE_DEVO_DATASETS", _W + "/embryo/datasets")   # Devo data folder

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


# Reuse data paths from the OT project dir.
OT_V3_DATA_DIR     = _W + "/260328_OTtraining/datasets_v3"
OT_MOSCOT_DATA_DIR = _W + "/260328_OTtraining/datasets_moscot_v2"
RECHUNKED_DATA_DIR = _W + "/260328_OTtraining/datasets_rechunked"
ORIG_DATA_DIR      = _DS + "/devo_pretraining_sets"
# TOME-lineage trajectories. Per-cell content is real cells; pairing is sampled
# from TOME's published CT transition table (Supp Table 4), preserving CT
# transition proportions instead of per-cell OT pairings (which have ~50%
# mispair at late stages in OT v3).
TOME_DATA_DIR      = _W + "/260328_OTtraining/datasets_tome"
PCA_DATA_DIR       = _W + "/260328_OTtraining/datasets_pca"
PCA_TRAINONLY_DIR  = _W + "/260328_OTtraining/datasets_pca_trainonly"
SCVI_DATA_DIR      = _W + "/260328_OTtraining/datasets_scvi"
SCVI_ZINB_DATA_DIR = _W + "/260328_OTtraining/datasets_v3_scvi_zinb"
RAWCOUNT_DATA_DIR  = _W + "/260328_OTtraining/datasets_v3_rawcount"
# OT v4 — fixed-CCA + per-pair tau_a + uniform marginals.
# See ../260328_OTtraining/precompute_ot_corrected.py.
OTV4_DATA_DIR                     = _W + "/260328_OTtraining/datasets_otv4"
OTV4_RAWCOUNT_DATA_DIR            = _W + "/260328_OTtraining/datasets_otv4_rawcount"
# OTv4 with growth_factor overridden to "unknown" on every frame of every
# trajectory. Forces denoiser to read source scRNA expression for CT identity
# 100% of training (vs the half-and-half default).
#
OTV4_ALLUNKNOWN_DATA_DIR          = _W + "/260328_OTtraining/datasets_otv4_allunknown"
OTV4_ALLUNKNOWN_RAWCOUNT_DATA_DIR = _W + "/260328_OTtraining/datasets_otv4_allunknown_rawcount"
# CELL-ALIGNMENT-FIXED data: late-stage trajectory pairing corrected.
_FX = _W + "/260328_OTtraining"
OTV4_FIXED_DATA_DIR                     = f"{_FX}/datasets_otv4_fixed"
OTV4_RAWCOUNT_FIXED_DATA_DIR            = f"{_FX}/datasets_otv4_rawcount_fixed"
OTV4_ALLUNKNOWN_FIXED_DATA_DIR          = f"{_FX}/datasets_otv4_allunknown_fixed"
OTV4_ALLUNKNOWN_RAWCOUNT_FIXED_DATA_DIR = f"{_FX}/datasets_otv4_allunknown_rawcount_fixed"
# ALL-TIMEPOINT data: full OT chain incl. held-out timepoints, ALL cell types
# retained (mask_heldout=False), per-frame 'split' train/heldout tag. One zarr trains both
# the all-timepoint model (all frames) and the train-only model (DEVO_TRAIN_SPLIT_ONLY=1).
OTV4_ALLTIME_DATA_DIR                   = f"{_FX}/datasets_otv4_alltime"
OTV4_ALLTIME_RAWCOUNT_DATA_DIR          = f"{_FX}/datasets_otv4_alltime_rawcount"

TOTAL_STEPS = 30000


KSWEEP_ROOT = _W + "/260826_ksweep"


def _ksweep_dir():
    """Directory of the per-study organoid OT builds, i.e. WHICH COUPLING SPACE they used.

    This was hardcoded to `datasets_ksweep_panel`, which made the coupling space of every
    Design A run invisible at the call site -- run_ksweep_ot.sh only writes that directory when
    DEVO_ORG_COUPLING_SPACE=panel is exported, while organoid_common's default is `hvg`. The
    space now has to be named, and it is recorded in the run's own config dump.
    """
    sp = os.environ.get("DEVO_ORG_COUPLING_SPACE", "hvg").strip()
    if sp not in ("hvg", "panel"):
        raise ValueError(f"DEVO_ORG_COUPLING_SPACE must be hvg|panel, got {sp!r}")
    # DEVO_ORG_POOL_K=<K>: the RATE-model builds, every cell replaced by the pooled profile of its K nearest cells
    # (261012_realism/build_pooled_zarrs.py). Unset = the original cells.
    _pk = os.environ.get("DEVO_ORG_POOL_K", "").strip()
    return f"{KSWEEP_ROOT}/datasets_ksweep_{sp}" + (f"_pool{int(_pk)}" if _pk else "")


def _pau_dir():
    """Paulsen (genotype, line) OT builds -- one zarr per group, same coupling space."""
    sp = os.environ.get("DEVO_ORG_COUPLING_SPACE", "hvg").strip()
    return os.environ.get(
        "DEVO_PAU_OT_DIR",
        _W + f"/260902_disease_design/datasets_paugeno_{sp}")


def _ksweep_slugs():
    """Study slugs registered in organoid_common, so --data choices track the registry."""
    import sys as _s
    _OR = _W + "/260701_organoid"
    if _OR not in _s.path:
        _s.path.insert(0, _OR)
    try:
        import organoid_common as _OC
        allk = list(_OC.KSWEEP_STUDIES)
        brain = [k for k, v in _OC.KSWEEP_STUDIES.items() if v.get("organ") == "brain"]
        return allk, brain
    except Exception:
        return ["brain_uzq", "brain_bha", "brain_tre", "panc_aug"], \
               ["brain_uzq", "brain_bha", "brain_tre"]


_KSWEEP_SLUGS, _KSWEEP_BRAIN = _ksweep_slugs()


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


# Schwarz 2026 second design: arm -> stages at which mutants are trained (see get_data_paths).
SCHWARZ2_ARMS = {"schwarz2_e14": ("e14",), "schwarz2_p4": ("p4",), "schwarz2_p14": ("p14",),
                 "schwarz2_e14p4": ("e14", "p4"), "schwarz2_e14p14": ("e14", "p14"), "schwarz2_p4p14": ("p4", "p14"),
                 # cross-species arm: NO mouse mutant in training; the Autism token is trained on human
                 # organoid pairs only (Li 2023, datasets/schwarz2_humanASD.zarr), next to mouse wild-type development
                 "schwarz2_xsp": ()}
# leave-one-genotype-out: the named gene is absent from training at every stage; see get_data_paths
SCHWARZ2_LOGO_GENES = ("Ash1l", "Bckdk", "Cul3", "Hnrnpu", "Kdm6b", "Kmt5b", "Ptchd1", "Setd5", "Trip12", "Usp7", "Wac")
SCHWARZ2_ARMS.update({f"schwarz2_logo_{g}": ("logo", g) for g in SCHWARZ2_LOGO_GENES})
# specificity controls of the cross-species arm: another HUMAN disease in place of the human Autism pairs
SCHWARZ2_ARMS.update({"schwarz2_xspSCZ": ("xdis", "SCZ"), "schwarz2_xspPTHS": ("xdis", "PTHS"), "schwarz2_xspSHAM": ("xdis", "SHAM")})
# wild type only: mouse wild-type development at the three stages and nothing else; no mutant, no disease token
SCHWARZ2_ARMS["schwarz2_wt"] = ("wtonly", "none")
# token x time: half of the wild-type time trajectories carry no disease token (D: "unknown", a zero vector) or a decoy disease name on
# every frame (K), so that a time step is not tied to the healthy token. Mutants are trained at one stage, as in e14 / p4. (datasets/schwarz2026/build_time_tokvar.py)
SCHWARZ2_ARMS.update({f"schwarz2_{st}{v}": ("tokvar", st, z) for st in ("e14", "p4") for v, z in (("D", "null"), ("K", "decoy"))})
# the same with half of the wild-type animals withheld (datasets/schwarz2026/build_time_folds.py)
SCHWARZ2_ARMS.update({"schwarz2_wtfA": ("wtonly", "_foldA"), "schwarz2_wtfB": ("wtonly", "_foldB")})


def get_data_paths(data_variant):
    """data_variant: 'ot_v3', 'ot_moscot', 'rechunked', 'random', or 'tome_mouse'."""
    if data_variant == "zscape":
        # Zebrafish knockout benchmark. ZSCAPE_ZARR = the training zarr of the held-out set (data_prep/build_devo_zarr.py).
        # ZSCAPE_ANCHOR=1 adds the three training zarrs of the embryo model at 0.20 in total (0.0667/0.0667/0.0666), so that
        # fine-tuning arms keep the embryo data; the arms from random initialization use 0.
        import zarr as _zarr, numpy as _np
        _z = os.environ["ZSCAPE_ZARR"]
        _an = os.environ.get("ZSCAPE_ANCHOR_DIR", _W + "/embryo/zarr")
        out = ({_z: 0.80, f"{_an}/devo_human_ot_alltime_data.zarr": 0.0667, f"{_an}/devo_mouse_ot_alltime_data.zarr": 0.0667,
                f"{_an}/devo_zebrafish_ot_alltime_data.zarr": 0.0666} if os.environ.get("ZSCAPE_ANCHOR", "0") == "1" else {_z: 1.0})
        for _p in out:
            if not os.path.isdir(_p):
                raise FileNotFoundError(_p)
            _v = _zarr.open_group(_p, mode="r")["video"]
            _rs = _np.expm1(_np.asarray(_v[:64]).astype(_np.float64).reshape(-1, _v.shape[-1])).sum(1)
            if not _np.allclose(_rs, 1e4, rtol=1e-2):
                raise ValueError(f"{_p} is not in model space: expm1 row sum {_rs.min():.0f}-{_rs.max():.0f}")
        print("  [data] zscape: " + ", ".join(f"{os.path.basename(k)} {v}" for k, v in out.items()) + "; scale guard passed", flush=True)
        return out
    if data_variant == "ot_v3":
        data_dir, prefix = OT_V3_DATA_DIR,     "devo_{}_ot_training_data.zarr"
    elif data_variant == "ot_moscot":
        data_dir, prefix = OT_MOSCOT_DATA_DIR, "devo_{}_ot_training_data.zarr"
    elif data_variant == "rechunked":
        data_dir, prefix = RECHUNKED_DATA_DIR, "devo_{}_training_data.zarr"
    elif data_variant == "random":
        data_dir, prefix = ORIG_DATA_DIR,      "devo_{}_training_data.zarr"
    elif data_variant == "tome_mouse":
        # Mouse-only TOME-lineage trajectories. Other species are not built
        # yet because TOME edges are mouse-only.
        return {
            os.path.join(TOME_DATA_DIR, "devo_mouse_tome_training_data.zarr"): 1.0,
        }
    elif data_variant == "tome_mouse_pairwise":
        # 12 per-pair zarrs, each T=2 (src, tgt). Sampled independently per
        # adjacent training-stage transition using TOME edges. Equal weights
        # → uniform sampling across pairs.
        base = _W + "/260328_OTtraining/datasets_tome_pairwise"
        pairs = [
            ("E3.5",  "E4.5"),  ("E4.5",  "E5.5"), ("E5.5",  "E6.25"),
            ("E6.25", "E6.5"),  ("E6.5",  "E7.0"), ("E7.0",  "E7.25"),
            ("E7.25", "E7.5"),  ("E7.5",  "E8.0"), ("E8.0",  "E9.5"),
            ("E9.5",  "E10.5"), ("E10.5", "E11.5"),("E11.5", "E12.5"),
        ]
        return {os.path.join(base, f"pair_{a}_{b}.zarr"): 1.0/len(pairs)
                for a, b in pairs}
    elif data_variant in ("pca_pc_trainonly", "pca_u_trainonly", "scvi"):
        # On-the-fly transform: dataloader reads gene-space OT v3 zarrs and
        # applies PCA / scVI encode per batch (see DEVO_PCA_TRANSFORM /
        # DEVO_SCVI_MODEL env vars in dataset.py). Run script must set those.
        data_dir, prefix = OT_V3_DATA_DIR, "devo_{}_ot_training_data.zarr"
    elif data_variant == "rawcount":
        # Raw-count zarrs (uint16). Train loop computes log1p(TP10K) for the
        # diffusion target and uses raw counts for the ZINB auxiliary loss.
        data_dir, prefix = RAWCOUNT_DATA_DIR, "devo_{}_ot_training_data.zarr"
    elif data_variant == "otv4":
        # OT v4 — fixed-CCA + per-pair tau_a + full-rank + uniform marginals.
        # Drop-in replacement for ot_v3.
        data_dir, prefix = OTV4_DATA_DIR, "devo_{}_ot_training_data.zarr"
    elif data_variant == "otv4_rawcount":
        # OT v4 trajectories rebuilt in raw-count space via fingerprint-hash
        # lookup against the unprocessed h5ads. Same trajectories as `otv4`,
        # uint16 raw counts. For ZINB-loss recipes.
        data_dir, prefix = OTV4_RAWCOUNT_DATA_DIR, "devo_{}_ot_training_data.zarr"
    elif data_variant == "otv4_allunknown":
        # Same trajectories/genes as otv4 but growth_factor overridden to
        # "unknown" on every frame. Removes the half-time CT-oracle shortcut
        # in source conditioning, forcing the denoiser to read source scRNA.
        data_dir, prefix = OTV4_ALLUNKNOWN_DATA_DIR, "devo_{}_ot_training_data.zarr"
    elif data_variant == "otv4_allunknown_rawcount":
        # otv4_allunknown but uint16 raw counts (for ZINB recipes).
        data_dir, prefix = OTV4_ALLUNKNOWN_RAWCOUNT_DATA_DIR, "devo_{}_ot_training_data.zarr"
    elif data_variant == "otv4_fixed":
        data_dir, prefix = OTV4_FIXED_DATA_DIR, "devo_{}_ot_training_data.zarr"
    elif data_variant == "otv4_alltime":
        # Full OT chain incl. held-out timepoints; all CTs retained; per-frame split tag.
        data_dir, prefix = OTV4_ALLTIME_DATA_DIR, "devo_{}_ot_alltime_data.zarr"
    elif data_variant == "otv4_alltime_rawcount":
        # otv4_alltime rebuilt in uint16 raw-count space (fingerprint-hash recovery against the
        # unprocessed h5ads -- the all-time zarr keeps neither raw counts nor a cell index).
        # For the ZINB count-EMISSION recipe: lambda_zinb>0 learns per-gene theta/pi, and
        # DEVO_ZINB_EMIT=sample at inference draws sparse non-negative counts instead of the
        # flow's dense unbounded vector (clipped output is only ~44% zeros vs 93.8% real).
        data_dir, prefix = OTV4_ALLTIME_RAWCOUNT_DATA_DIR, "devo_{}_ot_alltime_data.zarr"
    elif data_variant == "organoid_alltime":
        # 4 organoid tissues, all-timepoint OT (full day chain + per-frame split tag).
        # For finetuning the all-timepoint embryo pretrain; DEVO_TRAIN_SPLIT_ONLY=1 keeps
        # only training-day frames, held-out days stay for eval. Human; 1925-gene lognorm.
        _ob = _W + "/260701_organoid/datasets_organoid_alltime"
        _ow = {"brain": 0.4, "intestine": 0.2, "lung": 0.2, "pancreas": 0.2}
        return {f"{_ob}/devo_organoid_{o}_ot_alltime_data.zarr": w for o, w in _ow.items()}
    elif data_variant == "organoid_brain_at":
        # Organoid stage A: BRAIN-ONLY all-timepoint organoid (the disease atlas is
        # brain-organoid-derived, so the gut organs are off-task here) + a 3-species devo anchor
        # to limit catastrophic forgetting. Pair with DEVO_TRAIN_SPLIT_ONLY=1: the zarr's
        # per-frame `split` tag keeps the 19 held-out organoid days out of training and
        # available as the Q1 test set.
        # The anchor is the otv4 ALLTIME zarrs -- the same data the v2u_hoct_* arms were
        # pretrained on -- so the finetune does not shift the anchor distribution under the arm.
        _ob = _W + "/260701_organoid/datasets_organoid_alltime"
        _an = _W + "/260328_OTtraining/datasets_otv4_alltime"
        return {
            f"{_ob}/devo_organoid_brain_ot_alltime_data.zarr": 0.80,
            f"{_an}/devo_human_ot_alltime_data.zarr":     0.0667,
            f"{_an}/devo_mouse_ot_alltime_data.zarr":     0.0667,
            f"{_an}/devo_zebrafish_ot_alltime_data.zarr": 0.0666,
        }
    elif data_variant == "organoid":
        # 4 organoid tissues (260701_organoid, fixed-OT), for organoid finetune.
        # Same 1925-gene lognorm space; human; stage="organoid culture day D"
        # (embeddings in GPT tsv, keys human_organoid...); gf half-known/half-unknown.
        # Weighted ~ by n_trajectories (brain 40k, gut organs 20k each).
        _ob = _W + "/260701_organoid/datasets_organoid_otfixed"
        _ow = {"brain": 0.4, "intestine": 0.2, "lung": 0.2, "pancreas": 0.2}
        return {f"{_ob}/devo_organoid_{o}_ot_training_data.zarr": w for o, w in _ow.items()}
    elif data_variant == "organoid_all_at" or data_variant.startswith("organoid_looat_"):
        # Organoid stage A: `organoid_brain_at` trained on BRAIN ONLY, which
        # made intestine/lung/pancreas a CROSS-ORGAN test for our model while the Task-1 baselines
        # are fitted per organ -- not a like-for-like comparison, and fine-tuning on brain measurably
        # HURT the other three (zero-shot beat fine-tuned; r2 fell to -2.2/-2.5).
        #
        #   organoid_all_at        all 4 organs      -> the FAIR within-organ comparison (held-out DAYS)
        #   organoid_looat_<organ> the other 3 only  -> CROSS-ORGAN generalisation (held-out ORGAN)
        #
        # Both keep the SAME 0.80 organoid / 0.20 three-species anchor split as organoid_brain_at, so
        # the only thing that changes is which organs are in. Organ weights are proportional to
        # n_trajectories (brain 40k, gut organs 20k each); the LOO arms are equal-weighted by
        # construction, which is also the cheapest read on whether organ balance matters at all.
        _ob = _W + "/260701_organoid/datasets_organoid_alltime"
        _an = _W + "/260328_OTtraining/datasets_otv4_alltime"
        _n = {"brain": 40000, "intestine": 20000, "lung": 20000, "pancreas": 20000}
        organs = list(_n)
        if data_variant.startswith("organoid_looat_"):
            held = data_variant[len("organoid_looat_"):]
            if held not in _n:
                raise ValueError(f"unknown LOO organ: {held} (expected one of {list(_n)})")
            organs = [o for o in organs if o != held]
        tot = sum(_n[o] for o in organs)
        paths = {f"{_ob}/devo_organoid_{o}_ot_alltime_data.zarr": round(0.80 * _n[o] / tot, 4)
                 for o in organs}
        paths[f"{_an}/devo_human_ot_alltime_data.zarr"] = 0.0667
        paths[f"{_an}/devo_mouse_ot_alltime_data.zarr"] = 0.0667
        paths[f"{_an}/devo_zebrafish_ot_alltime_data.zarr"] = 0.0666
        return paths
    elif data_variant in ("organoid_allstudy",) or data_variant.startswith("organoid_paugeno"):
        #
        # organoid_allstudy -- ALL registered brain studies with PER-STUDY OT, which no existing
        #   variant provided: `organoid_all_at` / `organoid_brain_at` read
        #   datasets_organoid_alltime/devo_organoid_brain_ot_alltime_data.zarr, the POOLED
        #   27-study build whose consecutive days are coupled across labs -- the exact thing
        #   per-study OT was introduced to fix. `organoid_loostudy_*` is per-study but always
        #   withholds one. This is the organoid pretrain stage for Design D: embryo -> here ->
        #   disease, with nothing held out.
        #
        # organoid_paugeno -- the above PLUS the four Paulsen (genotype, line) chains, whose
        #   perturbation token rides in the `drug` slot (ESM-2). Both ARID1B and SUV420H1 are
        #   present, so the genotype contrast is between two SEEN tokens; this is not a
        #   zero-shot design (the conditioning-prior gate ruled that out).
        import sys as _sys
        _OR = _W + "/260701_organoid"
        if _OR not in _sys.path:
            _sys.path.insert(0, _OR)
        import organoid_common as _OC
        _ks = _ksweep_dir()
        _an = _W + "/260328_OTtraining/datasets_otv4_alltime"
        # Promote the studies whose per-study OT now exists. Gated on the ARTIFACT, and called
        # HERE rather than at import: training wants every study with a usable coupling, but
        # organoid_common.KSWEEP_STUDIES also feeds organoid_baselines_designA.training_studies(),
        # so merging globally would silently move Design A's Delta-t-linear baseline from the
        # 7-study fit its published numbers used to a 16-study one.
        #
        # CONSEQUENCE TO CARRY FORWARD: a model trained here sees 17 brain studies, so its linear
        # baseline should be refit on the same 17 -- that is a deliberate re-scoring, not
        # something to inherit by accident. See TRAINING_DESIGN.md sec 1a.
        _merged = _OC.merge_pending_ot()
        _keep = [k for k, v in _OC.KSWEEP_STUDIES.items() if v.get("organ") == "brain"]
        # DEVO_ALLSTUDY_HOLDOUT: studies withheld from training so a checkpoint can be selected on
        # data the model never saw. Two, not one: the earliest-saturated rule needs an ACROSS-STUDY
        # SE, which is undefined at k=1 -- leave-one-out cannot derive a checkpoint at all.
        #
        # Measured on the Design A conv sweep (8 studies x 3 seeds x 21 steps): a k-study subsample
        # reproduces the full 8-study pick only 14% (k=2), 19% (k=3), 21% (k=4), 29% (k=6) of the
        # time, with picks spanning 30500-38000 at every k. So the selection is noisy however many
        # are held out -- use it to CONFIRM the plateau and check that backward converged, not to
        # chase an argmax. 40k stays the a-priori default.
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
        if data_variant.startswith("organoid_paugeno"):
            # DROP the pooled brain_pau chain when the genotype chains are in. Two reasons,
            # and the second is disqualifying:
            #  1. brain_pau is ONE 13-frame chain over every Paulsen day, and 0 of its 12
            #     transitions stay inside a single (genotype, line) -- d28 SUV/Mito210 ->
            #     d32 control/GM08330 -> d35 ARID1B -> d36 SUV/GM23338. Those couplings
            #     supervise transitions between different cultures.
            #  2. It writes drug="none" for EVERY Paulsen cell, including the ARID1B and
            #     SUV420H1 cells that the genotype chains label ARID1B / KMT5B. Keeping both
            #     puts the same cells in training twice under contradictory perturbation
            #     tokens, which is precisely the signal this design is trying to learn.
            # Cost: the days that exist only in the pooled chain (d36 SUV/GM23338, d38
            # SUV/Mito294, d105 CHD8/WA01, d108 CHD8/GM08330, d178 unedited/Mito210) are
            # single-day groups, uncouplable on their own, so they leave training entirely.
            _keep = [k for k in _keep if k != "brain_pau"]
            _z = {k: v for k, v in _z.items() if k != "brain_pau"}
            _n = {k: v for k, v in _n.items() if k != "brain_pau"}
            _pg = _pau_dir()
            for k in _OC.PAULSEN_GENO:
                _z[k] = f"{_pg}/devo_organoid_{k}_ot_alltime_data.zarr"
                _n[k] = len(_OC.PAULSEN_GENO[k]["days"])
        _missing = [k for k, z in _z.items() if not os.path.exists(z)]
        if _missing:
            raise FileNotFoundError(f"{data_variant}: no OT build for {_missing}")
        _tot = sum(_n.values())
        # weight by chain length, same rule as loostudy, so adding the short Paulsen chains
        # does not silently up-weight them relative to a 13-day study
        paths = {_z[k]: round(0.80 * _n[k] / _tot, 4) for k in _z}
        paths[f"{_an}/devo_human_ot_alltime_data.zarr"] = 0.0667
        paths[f"{_an}/devo_mouse_ot_alltime_data.zarr"] = 0.0667
        paths[f"{_an}/devo_zebrafish_ot_alltime_data.zarr"] = 0.0666
        return paths
    elif data_variant.startswith("organoid_foldemb"):
        # ORGANOID 5-FOLD FINE-TUNE: the fold's training studies exactly as `organoid_fold<k>` below (same studies, same
        # chain-length weights), scaled to 0.80, plus the three embryo species of the pretrain at 0.0667 / 0.0667 / 0.0666 -- the anchor split of
        # `organoid_loostudy_`. Used with a warm start from the embryo pretrain (run_designA_train.sh MODE=f5lf).
        import sys as _sys
        _OR = _W + "/260701_organoid"
        if _OR not in _sys.path:
            _sys.path.insert(0, _OR)
        import organoid_common as _OC
        _k = int(data_variant[len("organoid_foldemb"):])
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
        _an = _W + "/260328_OTtraining/datasets_otv4_alltime"
        paths = {_z[s]: round(0.80 * _n[s] / _tot, 4) for s in _keep}
        paths[f"{_an}/devo_human_ot_alltime_data.zarr"] = 0.0667
        paths[f"{_an}/devo_mouse_ot_alltime_data.zarr"] = 0.0667
        paths[f"{_an}/devo_zebrafish_ot_alltime_data.zarr"] = 0.0666
        print(f"  [data] organoid fold {_k} + embryo anchor: held out {_held}; {len(_keep)} studies at 0.80, 3 species at 0.20", flush=True)
        return paths
    elif data_variant.startswith("organoid_fold"):
        # ORGANOID 5-FOLD: one model for all organs, organoid data only (no embryo), from random init -- the a5la
        # recipe of Figure 3 -- trained on every per-study HVG build EXCEPT the held-out fold (organoid_common.ORGANOID_FOLDS).
        # Weights proportional to chain length (days), renormalised to 1: the same rule as organoid_loostudyonly_.
        import sys as _sys
        _OR = _W + "/260701_organoid"
        if _OR not in _sys.path:
            _sys.path.insert(0, _OR)
        import organoid_common as _OC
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
    elif data_variant.startswith("organoid_loostudyonly_"):
        # DESIGN A, arm a5: leave-one-study-out within brain WITHOUT any embryo data. Same 7 per-study chains and the same
        # chain-length weights as `organoid_loostudy_*` below, but the three embryo species zarrs (20% there) are left out and the organoid
        # weights are renormalised to 1. Trained from random init, it isolates what the embryo data contribute (a4 = from scratch WITH the
        # 20% embryo anchor; a2 = embryo pretrain + finetune). Must be matched BEFORE the `organoid_loostudy_` prefix.
        import sys as _sys
        _OR = _W + "/260701_organoid"
        if _OR not in _sys.path:
            _sys.path.insert(0, _OR)
        import organoid_common as _OC
        _held = data_variant[len("organoid_loostudyonly_"):]
        _brain = [k for k, v in _OC.KSWEEP_STUDIES.items() if v.get("organ") == "brain"]
        if _held not in _brain:
            raise ValueError(f"unknown LOO study: {_held} (brain studies: {_brain})")
        _keep = [k for k in _brain if k != _held]
        _ks = _ksweep_dir()
        _z = {k: f"{_ks}/devo_organoid_{k}_ot_alltime_data.zarr" for k in _keep}
        _missing = [k for k, z in _z.items() if not os.path.exists(z)]
        if _missing:
            raise FileNotFoundError(f"organoid_loostudyonly_{_held}: no OT build for {_missing}")
        _n = {k: len(_OC.KSWEEP_STUDIES[k]["days"]) for k in _keep}
        _tot = sum(_n.values())
        return {_z[k]: round(_n[k] / _tot, 4) for k in _keep}
    elif data_variant.startswith("organoid_loostudy_"):
        # DESIGN A: leave-one-STUDY-out within brain. `organoid_looat_<organ>` above is
        # leave-one-ORGAN-out and does NOT answer whether the model transfers across lab/protocol
        # inside one organ, which is what Design A asks. Trains on every registered brain study
        # EXCEPT the held-out one, each weighted by its OT trajectory count, keeping the same
        # 0.80 organoid / 0.20 three-species anchor split as every other organoid variant so the
        # ONLY thing that changes is which studies are in.
        import sys as _sys
        _OR = _W + "/260701_organoid"
        if _OR not in _sys.path:
            _sys.path.insert(0, _OR)
        import organoid_common as _OC
        _held = data_variant[len("organoid_loostudy_"):]
        _brain = [k for k, v in _OC.KSWEEP_STUDIES.items() if v.get("organ") == "brain"]
        if _held not in _brain:
            raise ValueError(f"unknown LOO study: {_held} (brain studies: {_brain})")
        _keep = [k for k in _brain if k != _held]
        _ks = _ksweep_dir()
        _an = _W + "/260328_OTtraining/datasets_otv4_alltime"
        _z = {k: f"{_ks}/devo_organoid_{k}_ot_alltime_data.zarr" for k in _keep}
        _missing = [k for k, z in _z.items() if not os.path.exists(z)]
        if _missing:
            raise FileNotFoundError(f"organoid_loostudy_{_held}: no OT build for {_missing}")
        _n = {k: len(_OC.KSWEEP_STUDIES[k]["days"]) for k in _keep}   # weight by chain length
        _tot = sum(_n.values())
        paths = {_z[k]: round(0.80 * _n[k] / _tot, 4) for k in _keep}
        paths[f"{_an}/devo_human_ot_alltime_data.zarr"] = 0.0667
        paths[f"{_an}/devo_mouse_ot_alltime_data.zarr"] = 0.0667
        paths[f"{_an}/devo_zebrafish_ot_alltime_data.zarr"] = 0.0666
        return paths
    elif data_variant.startswith("organoid_study_"):
        # 260826 k-TIMEPOINT SWEEP. ONE publication's own day chain, OT-coupled within that
        # study only. Motivation: pooled cross-study OT couples consecutive days across labs,
        # and two studies at the SAME day differ 5.17x more in CT composition (median L1 1.720)
        # than one study's ADJACENT days (0.333) -- so a pooled coupling transports mostly batch.
        # Same 0.80 organoid / 0.20 three-species anchor split as organoid_all_at, so the ONLY
        # change from the shipped stage-A recipe is which organoid zarr is in.
        # The k-sweep withholds late days at TRAINING time via EXTRA_EXCLUDE -> DEVO_EXCLUDE_STAGES;
        # one zarr per study serves every k.
        _slug = data_variant[len("organoid_study_"):]
        _space = ""
        for _sp in ("_hvg", "_panel"):
            if _slug.endswith(_sp):
                _slug, _space = _slug[:-len(_sp)], _sp
                break
        _ob = (_W + "/260826_ksweep/datasets_ksweep"
               + _space)
        _an = _W + "/260328_OTtraining/datasets_otv4_alltime"
        _z = f"{_ob}/devo_organoid_{_slug}_ot_alltime_data.zarr"
        if not os.path.isdir(_z):
            raise FileNotFoundError(f"k-sweep zarr missing: {_z} (run 260826_ksweep/run_ksweep_ot.sh)")
        return {
            _z: 0.80,
            f"{_an}/devo_human_ot_alltime_data.zarr":     0.0667,
            f"{_an}/devo_mouse_ot_alltime_data.zarr":     0.0667,
            f"{_an}/devo_zebrafish_ot_alltime_data.zarr": 0.0666,
        }
    elif data_variant in ("disease_v2A", "disease_v2B", "disease_v2C", "disease_v3B", "disease_v3C"):
        # the Autism-trained round. ONE stage at 0.50 disease / 0.50
        # per-study organoid time series for the whole finetune -- the 0.99 stage is dropped,
        # because time-series pairs are the only data with a non-zero delta-u. The anchor is the
        # SAME 15-study per-study mix as disease_ot_ps (recursing into organoid_allstudy, embryo
        # anchors stripped), so the only changes are the disease zarr and the fixed 0.50 weight.
        #   v2A: 7 legacy diseases + Autism, one donor pair withheld per eligible disease
        #   v2B: the same without Schizophrenia (zero-shot hold-out)
        dis = _W + f"/datasets/{data_variant}_trainset.zarr"
        if not os.path.isdir(dis):
            raise FileNotFoundError(f"{dis} missing (260819_disease_organoid/run_ot_build_v2.sh)")
        w = 0.5
        _full = get_data_paths("organoid_allstudy")
        anchor = {k: v for k, v in _full.items() if "datasets_otv4_alltime" not in k}
        assert anchor, "per-study organoid anchor came out empty"
        tot = sum(anchor.values())
        out = {dis: w}
        for k, v in anchor.items():
            out[k] = round((1.0 - w) * v / tot, 6)
        # SCALE GUARD. The dataloader does NOT normalise outside ZINB mode, so every
        # zarr in the mixture must already be log1p(TP10K) on the panel. The v2 disease zarrs were
        # 10.2x off (expm1 row sum ~900) and nothing checked. v3 builds are checked here.
        if data_variant.startswith("disease_v3"):
            import zarr as _zarr, numpy as _np
            for _p in out:
                _v = _zarr.open_group(_p, mode="r")["video"]
                _x = _np.asarray(_v[:64]).astype(_np.float64).reshape(-1, _v.shape[-1])
                _rs = _np.expm1(_x).sum(1)
                if not _np.allclose(_rs, 1e4, rtol=1e-2):
                    raise ValueError(f"{_p} is not in model space: expm1 row sum "
                                     f"{_rs.min():.0f}-{_rs.max():.0f}, expected 10000")
            print(f"  [data] scale guard: all {len(out)} zarrs sum to 1e4 after expm1", flush=True)
        print(f"  [data] {data_variant}: disease {w} ({os.path.basename(dis)}) + {len(anchor)} "
              f"per-study organoid zarrs {round(1.0 - w, 4)}", flush=True)
        return out
    elif data_variant in SCHWARZ2_ARMS:
        # Second design: one shared Autism disease token + the knocked-out gene
        # in the drug slot (datasets/schwarz2026/build_schwarz2.py). The arm names the stage(s) at which
        # MUTANTS are trained; wild-type time trajectories cover all three stages in every arm.
        #   one stage   wild-type time 0.50 + disease pairs at that stage 0.50
        #   two stages  wild-type time 0.40 + disease pairs 0.20 + 0.20 + mutant time pairs between them 0.20
        _ds = _W + "/datasets"
        _st = SCHWARZ2_ARMS[data_variant]
        if len(_st) == 3 and _st[0] == "tokvar":
            out = {f"{_ds}/schwarz_time.zarr": 0.25, f"{_ds}/schwarz_time_{_st[2]}.zarr": 0.25, f"{_ds}/schwarz2_dis_{_st[1]}.zarr": 0.5}
        elif len(_st) == 2 and _st[0] == "wtonly":
            out = {f"{_ds}/schwarz_time{_st[1] if _st[1] != 'none' else ''}.zarr": 1.0}
        elif len(_st) == 2 and _st[0] == "xdis":
            out = {f"{_ds}/schwarz_time.zarr": 0.5, f"{_ds}/schwarz2_human{_st[1]}.zarr": 0.5}
        elif len(_st) == 2 and _st[0] == "logo":
            # all three stages for the other 10 genotypes; the named gene never appears (datasets/schwarz2026/build_logo.py)
            out = {f"{_ds}/schwarz_time.zarr": 0.4, **{f"{_ds}/schwarz2_logo/{_st[1]}_dis_{x}.zarr": 0.2 for x in ("e14", "p4", "p14")}}
        elif len(_st) == 0:
            out = {f"{_ds}/schwarz_time.zarr": 0.5, f"{_ds}/schwarz2_humanASD.zarr": 0.5}
        elif len(_st) == 1:
            out = {f"{_ds}/schwarz_time.zarr": 0.5, f"{_ds}/schwarz2_dis_{_st[0]}.zarr": 0.5}
        else:
            out = {f"{_ds}/schwarz_time.zarr": 0.4, f"{_ds}/schwarz2_dis_{_st[0]}.zarr": 0.2,
                   f"{_ds}/schwarz2_dis_{_st[1]}.zarr": 0.2, f"{_ds}/schwarz2_mtime_{_st[0]}_{_st[1]}.zarr": 0.2}
        import zarr as _zarr, numpy as _np
        for _p in out:
            if not os.path.isdir(_p):
                raise FileNotFoundError(f"{_p} missing (datasets/schwarz2026/run_build_schwarz2.sh)")
            _v = _zarr.open_group(_p, mode="r")["video"]
            _rs = _np.expm1(_np.asarray(_v[:64]).astype(_np.float64).reshape(-1, _v.shape[-1])).sum(1)
            if not _np.allclose(_rs, 1e4, rtol=1e-2):
                raise ValueError(f"{_p} is not in model space: expm1 row sum {_rs.min():.0f}-{_rs.max():.0f}")
        print(f"  [data] {data_variant}: mutants trained at {_st}; " + ", ".join(f"{os.path.basename(k)} {v}" for k, v in out.items()) + "; scale guard passed", flush=True)
        return out
    elif data_variant in ("schwarz_S", "schwarz_G1", "schwarz_G2"):
        # Schwarz 2026 mouse cortex, mutants over developmental stage.
        # Two zarrs from datasets/schwarz2026/build_schwarz.py: wild-type time trajectories
        # (E14.5 -> P4 -> P14, the only data with a non-zero delta-u) and wild-type -> mutant pairs at
        # one stage. S withholds every mutant at P4; G1 / G2 withhold P4 for one fold of genotypes.
        # No embryo anchor: the question is the mutant effect at a held-out stage, and the embryo
        # zarrs carry a train/held-out frame split that this launcher path does not configure.
        _ds = _W + "/datasets"
        out = {f"{_ds}/schwarz_mut_{data_variant.split('_')[1]}.zarr": 0.55, f"{_ds}/schwarz_time.zarr": 0.45}
        import zarr as _zarr, numpy as _np
        for _p in out:
            if not os.path.isdir(_p):
                raise FileNotFoundError(f"{_p} missing (datasets/schwarz2026/run_build_schwarz.sh)")
            _v = _zarr.open_group(_p, mode="r")["video"]
            _rs = _np.expm1(_np.asarray(_v[:64]).astype(_np.float64).reshape(-1, _v.shape[-1])).sum(1)
            if not _np.allclose(_rs, 1e4, rtol=1e-2):
                raise ValueError(f"{_p} is not in model space: expm1 row sum {_rs.min():.0f}-{_rs.max():.0f}")
        print(f"  [data] {data_variant}: mutant pairs 0.55 + wild-type time 0.45; scale guard passed", flush=True)
        return out
    elif data_variant in ("disease_ot_ps_s1", "disease_ot_ps"):
        # PER-STUDY-OT variant of disease_ot. Identical disease zarr and identical
        # mixing weights; the only change is the ANCHOR, which becomes the 15-study PER-STUDY OT
        # mix instead of the pooled 27-study alltime zarr.
        #
        # WHY: the pooled build's couplings link cells across publications -- 29 of its 41
        # adjacent day transitions share no study at all -- so the anchor was teaching protocol
        # differences as developmental ones while the disease head was being trained on top.
        # D1 measured what per-study OT buys: accuracy indistinguishable (16/32 cells, median
        # +0.015) but the R^2 seed spread collapsed 0.78 -> 0.09 and one donor was rescued.
        # Reproducibility alone is worth it for a run whose read-out is a proportion delta.
        # RECHUNKED store. The original is chunked (1, 2, 1925) = 439,999 chunk
        # files, one per row, and at 0.99 disease weight 99% of reads hit it: measured 94
        # steps/min against ~1000 for the organoid run. dataset.py:496 reads ONE chunk per I/O,
        # so a 1-row chunk means one I/O per sample. 64 rows/chunk matches every other build.
        # The original file is left in place; nothing that already read it changes.
        _c64 = _W + "/datasets/disease_ot_trainset_c64.zarr"
        dis = _c64 if os.path.exists(_c64) else \
              _W + "/datasets/disease_ot_trainset.zarr"
        w = 0.5 if data_variant.endswith("_s1") else 0.99
        # Reuse the SAME definition organoid_allstudy uses -- recursing into it rather than
        # restating the 15-study mix, so the two cannot drift. Strip the three embryo anchors:
        # the stock disease_ot has no embryo term, and this variant must differ from it in
        # exactly ONE thing (pooled organoid anchor -> per-study organoid anchor).
        _full = get_data_paths("organoid_allstudy")
        anchor = {k: v for k, v in _full.items() if "datasets_otv4_alltime" not in k}
        assert anchor, "per-study organoid anchor came out empty"
        tot = sum(anchor.values())
        out = {dis: w}
        for k, v in anchor.items():
            out[k] = round((1.0 - w) * v / tot, 6)
        print(f"  [data] {data_variant}: disease {w} + {len(anchor)} per-study organoid zarrs "
              f"{round(1.0 - w, 4)} (embryo anchors stripped, as in stock disease_ot)", flush=True)
        return out
    elif data_variant in ("disease_ot_s1", "disease_ot", "disease_ct_s1", "disease_ct"):
        # Organoid stage B: two mixing stages (the original V1 recipe):
        #   *_s1 : 0.5 disease / 0.5 HNOCA   -- the heavy anchor is what keeps stage conditioning
        #                                       alive; stage 2 is 0.99 disease at a SINGLE stage
        #                                       and erodes it (measured, PLAN SS4 read-out b)
        #   *    : 0.99 disease / 0.01 HNOCA
        # `_ot` = the OT-coupled within-publication build (PLAN SS5), the only one under which a
        # cell-type PROPORTION change is supervised. `_ct` = the legacy CT-matched build, kept
        # only for a head-to-head if attribution is challenged (verified: gf[f0]==gf[f1] in
        # 440,000/440,000 of its pairs, so it cannot teach a composition change).
        _dd = _DS + "/devo_pretraining_sets"
        # the OT build is OURS and lives in our datasets dir (the original devo_pretraining_sets is
        # not writable by us); the legacy CT-matched build stays where the original author wrote it.
        dis = (_W + "/datasets/disease_ot_trainset.zarr"
               if data_variant.startswith("disease_ot")
               else f"{_dd}/disease_train_sets2_ascii.zarr")
        # ANCHOR: our OT-fixed brain-organoid alltime zarr, NOT the original hnoca_cleanedmeta_trainset.
        # Same biological data (HNOCA brain organoid), but chunked (64, 61, 1925) instead of
        # (1, 42, 1925). Measured on this filesystem: 36.7 rows/s vs 11.3 rows/s -- the original file is
        # one row per chunk, i.e. 40,000 tiny 56 KB files, and the store is IOPS-bound on them.
        # At the old rate stage 1 ran below 0.55 steps/s (>50 h for 100k steps) and was not viable.
        # Stage coverage is unchanged: DEVO_TRAIN_SPLIT_ONLY keeps 42/61 frames = the same 42
        # training days the original train-only file contains, and ours additionally EXCLUDES the 19
        # held-out organoid days by construction, which his file cannot express.
        hnoca = (_W + "/260701_organoid/"
                 "datasets_organoid_alltime/devo_organoid_brain_ot_alltime_data.zarr")
        w = 0.5 if data_variant.endswith("_s1") else 0.99
        return {dis: w, hnoca: round(1.0 - w, 2)}
    elif data_variant == "otv4_rawcount_fixed":
        data_dir, prefix = OTV4_RAWCOUNT_FIXED_DATA_DIR, "devo_{}_ot_training_data.zarr"
    elif data_variant == "otv4_allunknown_fixed":
        data_dir, prefix = OTV4_ALLUNKNOWN_FIXED_DATA_DIR, "devo_{}_ot_training_data.zarr"
    elif data_variant == "otv4_allunknown_rawcount_fixed":
        data_dir, prefix = OTV4_ALLUNKNOWN_RAWCOUNT_FIXED_DATA_DIR, "devo_{}_ot_training_data.zarr"
    elif data_variant == "scvi_zinb":
        # Pre-transformed latent zarrs from a ZINB-likelihood scVI fit on
        # raw counts (see transform_zarr_to_scvi_zinb.py). gene_size = 30.
        data_dir, prefix = SCVI_ZINB_DATA_DIR, "devo_{}_ot_training_data.zarr"
    else:
        raise ValueError(f"unknown data_variant: {data_variant}")
    ratio = {
        os.path.join(data_dir, prefix.format("zebrafish")): 0.33,
        os.path.join(data_dir, prefix.format("mouse")):     0.34,
        os.path.join(data_dir, prefix.format("human")):     0.33,
    }
    # DIAGNOSTIC ONLY (DEVO_ONLY_SPECIES): restrict training to one species. The loader picks
    # a zarr once per __iter__ and then walks ALL of its 6250 chunks -- ~781 batches -- before
    # picking again, so a short smoke run can easily never see mouse at all. A species-scoped
    # check (e.g. the mouse-only cell-type holdout) is unfalsifiable without this.
    only = os.environ.get("DEVO_ONLY_SPECIES", "").strip()
    if only:
        ratio = {p: 1.0 for p in ratio if f"_{only}_" in os.path.basename(p)}
        if not ratio:
            raise ValueError(f"DEVO_ONLY_SPECIES={only} matched no zarr for {data_variant}")
        print(f"[data] DEVO_ONLY_SPECIES={only} -> {list(ratio)}", flush=True)
    return ratio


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
        # RESUME FIX: offset the seed by the resume step. The zarr pick sequence (dataset.py random.choices) is seeded from
        # here, so a resumed run used to REPLAY the pick sequence from step 0 -- a 7,500-step tail could see no mouse data at all
        # . Weights come from the checkpoint, so only the data
        # order changes, and an uninterrupted run (resume step 0) is unchanged.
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
    parser.add_argument("--name", required=True, help="Run name (e.g., gpt_random_rechunked_isofix)")
    parser.add_argument("--llama", type=str, default="false")
    parser.add_argument("--data", type=str, default="otv4",
                        choices=["zscape", "ot_v3", "ot_moscot", "rechunked", "random", "tome_mouse", "tome_mouse_pairwise",
                                 "pca_pc", "pca_u", "pca_pc_tp", "pca_u_tp",
                                 "pca_pc_trainonly", "pca_u_trainonly",
                                 "scvi", "scvi_zinb", "rawcount",
                                 "otv4", "otv4_rawcount",
                                 "otv4_allunknown", "otv4_allunknown_rawcount",
                                 "otv4_fixed", "otv4_rawcount_fixed",
                                 "otv4_allunknown_fixed", "otv4_allunknown_rawcount_fixed",
                                 "otv4_alltime", "otv4_alltime_rawcount", "organoid_alltime",
                                 "organoid", "organoid_brain_at", "organoid_all_at",
                                 "organoid_looat_brain", "organoid_looat_intestine",
                                 "organoid_looat_lung", "organoid_looat_pancreas",
                                 "disease_ot_s1", "disease_ot",
                                 "disease_ot_ps_s1", "disease_ot_ps",
                                 "disease_v2A", "disease_v2B", "disease_v2C", "disease_v3B", "disease_v3C",
                                 "schwarz_S", "schwarz_G1", "schwarz_G2", *SCHWARZ2_ARMS,
                                 "disease_ct_s1", "disease_ct"]
                                # 260826 k-sweep / 260830 Design A: derived from
                                # organoid_common.KSWEEP_STUDIES so registering a study there is
                                # sufficient -- this list used to be hardcoded and silently
                                # rejected every study added later.
                                + [f"organoid_study_{_s}{_sp}"
                                   for _s in _KSWEEP_SLUGS
                                   for _sp in ("", "_hvg", "_panel")]
                                + [f"organoid_loostudy_{_s}" for _s in _KSWEEP_BRAIN]
                                + [f"organoid_loostudyonly_{_s}" for _s in _KSWEEP_BRAIN]
                                + [f"organoid_fold{_k}" for _k in range(1, 6)] + [f"organoid_foldemb{_k}" for _k in range(1, 6)]      # organoid 5-fold
                                # all-brain per-study OT (the Design D organoid
                                # pretrain) and the same plus the four Paulsen genotype chains.
                                + ["organoid_allstudy", "organoid_paugeno"],
                        help="Training data variant. Default otv4 (fixed-CCA + uniform marginals).")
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
                        help="Checkpoint save interval (steps). Lower it for short jobs that can be preempted.")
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
                    else 2 if cli_args.data in ("tome_mouse_pairwise", "pca_pc_tp", "pca_u_tp")
                    else 20 if cli_args.data in ("otv4_alltime", "otv4_alltime_rawcount", "zscape")  # full chain: mouse T=20; zscape = same as the pretrained checkpoints
                    else 62 if (cli_args.data in ("organoid", "organoid_alltime", "organoid_brain_at",
                                              "organoid_all_at")
                                or cli_args.data.startswith("organoid_looat_"))
                    # Organoid stage B: disease pairs are T=2 but the HNOCA anchor is long,
                    # so the cap must clear the anchor. Inert while DEVO_DYNAMIC_MAXLEN=1 (the
                    # default), which pads each batch to its OWN length and never truncates --
                    # each batch is a single zarr, so disease batches get 2 and HNOCA its own T.
                    # 260826 k-sweep: study chains are T=6-13 but the otv4_alltime anchor is
                    # T=20, so the cap must clear the ANCHOR, not the organoid zarr. Inert while
                    # DEVO_DYNAMIC_MAXLEN=1 pads each batch to its own length.
                    else 20 if cli_args.data.startswith("organoid_study_")
                    else 62 if cli_args.data in ("disease_ot_s1", "disease_ot",
                                                 "disease_ot_ps_s1", "disease_ot_ps",
                                                 "disease_v2A", "disease_v2B", "disease_v2C", "disease_v3B", "disease_v3C",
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
