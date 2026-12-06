"""Training of CellFlow in a PCA latent (CellFlow-pca) on the three species.

A centred PCA with 100 components is fitted on the training matrix (all rows of all training pairs, 1,925 genes) and
the flow-matching model is trained on the PC scores. Predictions are decoded back to the 1,925 genes at inference.
The condition is the same as for the gene-space model (target time and one-hot species).

Usage   python cellflow_pca.py <total_iterations> <chunk> [n_components=100]
        (the benchmark models: 300000 60000; a sweep checkpoint is written only at chunk boundaries)
Env     CF_PREFIX        name prefix of every file that the run writes
        CF_OUT_DIR       folder of the final checkpoint and the PCA basis (default work/baselines/checkpoints/cellflow_ckpt)
        CF_SWEEP_DIR     folder of the checkpoints written every CF_SWEEP_EVERY iterations (default <CF_OUT_DIR>/sweep)
        CF_RANDOM_PAIRS=1  train on every ordered pair of training frames (i, j), j > i, as Devo does
        CF_BALANCED=1    equal share of training steps per species (lib/cf_balanced_sampler.py)
        BASE_SHARED_U=1  condition on the cross-species coordinate U (lib/baseline_cond.py)
        BASE_SRC_COND    0 for the benchmark models (target time only)
        CF_TUTORIAL_ARCH 0 for the benchmark models
        CF_SEED          seed of the parameter initialisation; CF_TRAIN_SEED (read by the local patch of CellFlow, see
                         configs/cellflow_local_patch.diff) seeds the batch order and the step noise
        CF_BATCH         batch size (default 1024)
Inputs  work/embryo/zarr/devo_<species>_ot_alltime_data.zarr (training frames, all unique cells per frame)
        work/embryo/datasets/mouse_data/seurat_object_<stage>_processed.h5ad (only for the two probes printed during training)
Outputs <CF_SWEEP_DIR>/<CF_PREFIX>_it<N>_CellFlow.pkl, <CF_OUT_DIR>/<CF_PREFIX>_CellFlow.pkl, <CF_OUT_DIR>/<CF_PREFIX>_BEST_CellFlow.pkl,
        <CF_OUT_DIR>/<CF_PREFIX>_PCABASIS.pkl ({mean, components, npc, balanced}; written before training starts)
Step    1 of methods/2_09_baselines_cellflow.md (launched by training/run_cf_alnu_grid.sh -> training/run_cf_ablate.sh).

The paper uses the checkpoint at 180,000 iterations (<CF_PREFIX>_it180000). The `_BEST` file is selected by a probe on
two scored test pairs and is not used. The probes call `predict` with max_steps=20, throw=False (a truncated solve);
they only print a number during training and do not enter any reported result.
Cells of the three held-out mouse cell types are removed from the TARGET side of the training pairs only;
 the PCA basis is fitted on the full matrix, held-out cell types included.
"""
import sys, os, time, numpy as np, pandas as pd, anndata as ad

# CF_PREFIX names every file that this script writes (checkpoints and the PCA basis).
import os as _os_cf
CF_PREFIX = _os_cf.environ.get("CF_PREFIX", "cf_pca100_xsp")

# CF_OUT_DIR: where this run writes its checkpoint, BEST, and latent (PCABASIS/VAEPARAMS).
import os as _os_out
CF_OUT_DIR = _os_out.environ.get("CF_OUT_DIR", str(bpaths.CKPT / "cellflow_ckpt"))
# CF_RANDOM_PAIRS=1: every ordered (i, j) with j > i, not just adjacent i -> i+1.
# Devo trains on random frame pairs. CellFlow conditions on a continuous target_time, so any gap is
# representable.
RANDOM_PAIRS = _os_out.environ.get("CF_RANDOM_PAIRS", "0") == "1"

_os_out.makedirs(CF_OUT_DIR, exist_ok=True)

_CK_DIR = CF_OUT_DIR

from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "lib"))
import bpaths
import jax
print("JAX:", jax.devices(), flush=True)
from baseline_data import load_otv4_species_frames, load_stage, stage_time, species_caps

# --- training cells and held-out cell types --------------------------------------------------
# Cells: all unique cells of the training frames of the alltime zarr. The rows of the zarr are OT
# trajectories, not cells, so the same cell recurs in many rows; unique_cells=True deduplicates within
# each frame. The species balance is set by the step sampling (cf_balanced_sampler), not by the pool size.
#
# Held-out cell types: removed on the TARGET side only, and for mouse only (zebrafish has its own
# cell type named 'hindbrain'). The PCA basis and the VAE latent are fitted on the full pool of the
# training frames, held-out cell types included, because those cells remain valid sources.
HELDOUT_CTS = {"first heart field", "forebrain/midbrain", "hindbrain"}
HELDOUT_CT_SPECIES = "mouse"


def _ho_target_mask(sp, ctv):
    """True where a row is a held-out-CT TARGET that must not be trained on."""
    import numpy as _np
    if ctv is None or sp != HELDOUT_CT_SPECIES:
        return _np.zeros(0, dtype=bool)
    return _np.isin(_np.char.lower(_np.asarray(ctv, dtype=str)), sorted(HELDOUT_CTS))

from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
import cellflow, anndata
# --- conditioning and architecture switches -----------------------------------------------------
# All three are opt-in. The benchmark models use BASE_SHARED_U=1, BASE_SRC_COND=0, CF_TUTORIAL_ARCH=0.
#   BASE_SHARED_U=1   cross-species developmental coordinate U instead of a per-species min-max
#   BASE_SRC_COND=1   add source_time and delta_time covariates; under RANDOM pairs the target
#                     time alone does not determine the transition, so a target-only condition is
#                     under-determined in a way the model's conditioning is not
#   CF_TUTORIAL_ARCH=1  the velocity field from docs/notebooks/201_zebrafish_continuous.ipynb --
#                     the closest published example to this task (continuous developmental time).
#                     Held constant across 4-5 of the 5 shipped tutorials: hidden [2048]x3,
#                     decoder [4096]x3, deterministic condition mode, cond_output_dropout 0.9,
#                     regularization 0, probability_path constant_noise 0.5, match_linear.
#                     What the tutorials genuinely VARY (and we therefore keep): embedding dim
#                     (256/128/64), pooling, batch size, iterations.
import baseline_cond as _BC
_SRC_COND = _BC.SRC_COND
_TUT = os.environ.get("CF_TUTORIAL_ARCH", "0").strip() == "1"
print(f"[cond] {_BC.describe()} tutorial_arch={_TUT}", flush=True)

# Velocity-field architecture. The default (512, 512) is what the benchmark models use.
# CF_TUTORIAL_ARCH=1 switches to the settings of the CellFlow tutorial 201_zebrafish_continuous.
_ARCH = dict(condition_embedding_dim=256, hidden_dims=(512, 512), decoder_dims=(512, 512))
if _TUT:
    import functools as _ft
    from cellflow.utils import match_linear as _match_linear
    _ARCH = dict(condition_embedding_dim=256,
                 hidden_dims=[2048, 2048, 2048], decoder_dims=[4096, 4096, 4096],
                 condition_mode="deterministic", regularization=0.0,
                 pooling="attention_token", cond_output_dropout=0.9,
                 probability_path={"constant_noise": 0.5},
                 match_fn=_ft.partial(_match_linear))


TOTAL = int(sys.argv[1]) if len(sys.argv) > 1 else 500000
CHUNK = int(sys.argv[2]) if len(sys.argv) > 2 else 5000
BATCH = int(os.environ.get("CF_BATCH", 1024))   # env, not positional: the argv slots differ per script
NPC = int(sys.argv[3]) if len(sys.argv) > 3 else 100
# Species balance is a property of the step sampling, not of the pool size: TrainSampler.sample()
# draws the source distribution uniformly, and one source distribution is one value of the `split`
# covariate, so a species with more frame pairs gets more steps. CF_BALANCED=1 weights that draw
# (cf_balanced_sampler). CF_MAXC and CF_DISTS are read for compatibility and are not used below.
MAXC = int(os.environ.get("CF_MAXC", 2000))
BALANCED = os.environ.get("CF_BALANCED", "0") == "1"
# replicas per species so each ends up with CF_DISTS source distributions
_NDIST = int(os.environ.get("CF_DISTS", 36))

SP_RANGE = {"mouse": (3.5, 12.5), "zebrafish": (3.3, 24.0), "human": (12.0, 15.5)}
def tnorm(sp, t):
    """Per-species min-max, or the shared cross-species U when BASE_SHARED_U=1."""
    return _BC.u_of(sp, t)

# --- build cross-species training data (1925 gene lognorm) ---
Xs, ctrl, tt, spc, split = [], [], [], [], []
st_ = []   # per-row SOURCE u
ho = []          # target-side held-out-CT flag, per row
ntr = 0
for sp in ["mouse", "zebrafish", "human"]:
    fr = load_otv4_species_frames(sp, None, alltime=True, unique_cells=True)  # train frames, ALL cells
    _pairs = ([(i, j) for i in range(len(fr)) for j in range(i + 1, len(fr))] if RANDOM_PAIRS
              else [(i, i + 1) for i in range(len(fr) - 1)])
    if RANDOM_PAIRS:
        print(f"  {sp}: {len(_pairs)} ordered pairs (j>i) vs {len(fr)-1} adjacent", flush=True)
    for i, j in _pairs:
        sX, tX = fr[i]["X"], fr[j]["X"]
        _ho_t = _ho_target_mask(sp, fr[j].get("ct")); tgt_tn = tnorm(sp, fr[j]["time"])
        src_tn = tnorm(sp, fr[i]["time"])   # BASE_SRC_COND: the pair's SOURCE stage
        for X, isc in [(sX, True), (tX, False)]:
            # held-out-CT rows are flagged, NOT dropped here: the PCA basis / VAE latent are fit
            # on the full pool below (those cells stay valid SOURCES); only the flow-matching
            # pairs are subset. Sources are never flagged -- target side only.
            _m = (np.zeros(X.shape[0], dtype=bool) if (isc or _ho_t.size == 0)
                  else _ho_t.astype(bool))
            ho += list(_m)
            Xs.append(X); ctrl += [isc] * X.shape[0]
            tt += [tgt_tn] * X.shape[0]; st_ += [src_tn] * X.shape[0]; spc += [sp] * X.shape[0]
            split += [(f"{sp}_{i}_{j}" if RANDOM_PAIRS else f"{sp}_{i}")] * X.shape[0]
        ntr += 1
Xg = np.vstack(Xs).astype(np.float32)      # [N,1925] lognorm
spc = np.array(spc)

# --- CENTERED PCA latent, matching the CellFlow tutorials -------------------------------
# As cfpp.centered_pca of the CellFlow tutorials: subtract the gene mean only and run PCA on the
# centred matrix; the latent holds unwhitened PC scores (no division by the singular values, no
# z-scoring of genes).
_mean = Xg.mean(0, keepdims=True).astype(np.float32)
pca = PCA(n_components=NPC, random_state=0).fit(Xg - _mean)
def to_latent(Xgene):  return pca.transform(Xgene.astype(np.float32) - _mean).astype(np.float32)
def to_gene(Z):        return np.clip(pca.inverse_transform(Z) + _mean, 0, None).astype(np.float32)
# Save the basis before training, so that inference can load the basis of this run.
try:
    import pickle as _pk
    with open(f"{_CK_DIR}/{CF_PREFIX}_PCABASIS.pkl", "wb") as _f:
        _pk.dump({"mean": _mean, "components": pca.components_, "npc": NPC,
                  "balanced": BALANCED}, _f)
    print(f"saved PCA basis -> {CF_PREFIX}_PCABASIS.pkl", flush=True)
except Exception as _e:
    print("PCA BASIS SAVE FAILED:", _e, flush=True)
print(f"PCA-{NPC} (centred, tutorial-style): explained var {pca.explained_variance_ratio_.sum():.3f} "
      f"| train {Xg.shape}", flush=True)

Z = to_latent(Xg)
obs = pd.DataFrame({"control": np.array(ctrl), "target_time": np.array(tt, np.float32),
                    "source_time": np.array(st_, np.float32),
                    "delta_time": (np.array(tt, np.float32) - np.array(st_, np.float32)),
                    "sp_mouse": (spc == "mouse").astype(np.float32),
                    "sp_zebra": (spc == "zebrafish").astype(np.float32),
                    "sp_human": (spc == "human").astype(np.float32),
                    "species": spc, "split": np.array(split)})
# PCA was fit on the FULL Xg above (held-out CTs included -- they stay valid sources).
# Only the training pairs are subset.
_keep = ~np.asarray(ho, dtype=bool)
print(f"HELDOUT_CT target-side: {(~_keep).sum():,} of {len(_keep):,} rows dropped from TRAINING; "
      f"PCA basis fit on all {Xg.shape[0]:,}", flush=True)
Z = Z[_keep]
obs = obs[_keep].reset_index(drop=True)
adata = ad.AnnData(X=Z, obs=obs); adata.obsm["X_pca"] = Z
print(f"train adata latent {adata.shape} | {ntr} transitions | ctrl {obs['control'].sum()}", flush=True)

_PC = {"time": ["target_time"], "spm": ["sp_mouse"], "spz": ["sp_zebra"], "sph": ["sp_human"]}
if _SRC_COND:
    _PC.update({"srct": ["source_time"], "dt": ["delta_time"]})
print(f"[cond] perturbation_covariates={sorted(_PC)}", flush=True)
cf = cellflow.model.CellFlow(adata, solver="otfm")
if BALANCED:
    # equal step share per species, by WEIGHTING the source-distribution draw rather than by
    # reshaping the data (see cf_balanced_sampler for why replicas were the wrong tool)
    import cf_balanced_sampler as _BS
    _BS.install({lab: lab.split("_")[0] for lab in set(split)})
cf.prepare_data(sample_rep="X_pca", control_key="control",
                perturbation_covariates=_PC,
                split_covariates=["split"])
# Model seed (parameter initialisation). Unset -> 0, the default of the CellFlow API. The batch order
# and the step noise are seeded by CF_TRAIN_SEED through the local patch of CellFlow. The data pool is
# not sampled (all unique cells), so it does not depend on a seed.
_CF_SEED = int(os.environ.get("CF_SEED", "0"))
print(f"[seed] CF_SEED={_CF_SEED} (data seed fixed at 0)", flush=True)
cf.prepare_model(**_ARCH, seed=_CF_SEED)

def real_target(stage):
    a = anndata.read_h5ad(bpaths.atlas_h5ad("mouse", stage), "r").to_memory()
    return (a.X.toarray() if hasattr(a.X, "toarray") else np.asarray(a.X)).astype(np.float32)

def predict_target(stage_tgt, stage_src, cf):
    src, _, _ = load_stage(stage_src, 3000)
    Zs = to_latent(src)
    sad = ad.AnnData(X=Zs, obs=pd.DataFrame(
        {"control": True, "target_time": np.float32(tnorm("mouse", stage_time(stage_tgt))),
                     # BASE_SRC_COND: inference must supply the SAME covariates training declared,
                     # or CellFlow conditions on a vector it was not fitted with.
                     **({"source_time": np.float32(tnorm("mouse", stage_time(stage_src))),
                         "delta_time": np.float32(tnorm("mouse", stage_time(stage_tgt)) - tnorm("mouse", stage_time(stage_src)))} if _SRC_COND else {}),
         "sp_mouse": np.float32(1.0), "sp_zebra": np.float32(0.0), "sp_human": np.float32(0.0),
         "species": "mouse", "split": "mouse_0"}, index=[str(i) for i in range(len(src))]))
    sad.obsm["X_pca"] = Zs
    pred = cf.predict(sad, sample_rep="X_pca", covariate_data=sad.obs, max_steps=20, throw=False)
    Zp = next(iter(pred.values())).astype(np.float32)
    return to_gene(Zp), src                     # decode latent -> 1925 gene lognorm

def deltacorr(stage_tgt, stage_src, cf):
    P, src = predict_target(stage_tgt, stage_src, cf)
    R = real_target(stage_tgt)
    real_d = R.mean(0) - src.mean(0); pred_d = P.mean(0) - src.mean(0)
    m = (np.std(real_d) > 0) & (np.std(pred_d) > 0)
    return (np.corrcoef(pred_d, real_d)[0, 1] if m else float("nan"))

PROBES = [("E8.25", "E8.0"), ("E13.5", "E12.5")]
print("iter,seconds,probe,delta_r", flush=True)
done = 0; t0 = time.time()
# Best-probe tracking: one "<prefix>_BEST" file is overwritten when the probe mean improves.
# The paper does not use this file (the probes are scored test pairs).
_best = -1e9; _best_iter = -1
while done < TOTAL:
    cf.train(num_iterations=min(CHUNK, TOTAL - done), batch_size=BATCH); done += CHUNK
    el = time.time() - t0
    _sc = []
    for tgt, srcs in PROBES:
        _d = deltacorr(tgt, srcs, cf)
        _sc.append(_d)
        print(f"{done},{el:.0f},{tgt}<-{srcs},{_d:.4f}", flush=True)
    _m = float(np.nanmean(_sc))
    print(f"PROBE_MEAN,{done},{_m:.4f}", flush=True)
    # CF_SWEEP_EVERY: write a checkpoint every N iterations (the paper uses the one at 180,000).
    _SW = int(os.environ.get("CF_SWEEP_EVERY", 0))
    if _SW and done % _SW == 0:
        try:
            cf.save(os.environ.get("CF_SWEEP_DIR", os.path.join(CF_OUT_DIR, "sweep")),
                    file_prefix=f"{CF_PREFIX}_it{done}", overwrite=True)
            print(f"SWEEP_CKPT iter={done}", flush=True)
        except Exception as _e:
            print("SWEEP SAVE FAILED:", _e, flush=True)
    if _m > _best:
        _best, _best_iter = _m, done
        try:
            cf.save(CF_OUT_DIR, file_prefix=f"{CF_PREFIX}_BEST", overwrite=True)
            print(f"BEST_CKPT iter={done} probe_mean={_m:.4f}", flush=True)
        except Exception as _e:
            print("BEST SAVE FAILED:", _e, flush=True)
print(f"BEST_OVERALL iter={_best_iter} probe_mean={_best:.4f}", flush=True)

# The predictions that are scored are written by the inference scripts (row-aligned to the test zarrs, full solve),
# not here.
print("CELLFLOW_PCA_DONE", flush=True)

# --- save the trained model (final iterate) ---
import os as _os
_os.makedirs(CF_OUT_DIR, exist_ok=True)
try:
    cf.save(CF_OUT_DIR, file_prefix=CF_PREFIX, overwrite=True)
    print(f'saved model -> {CF_OUT_DIR}/{CF_PREFIX}', flush=True)
except Exception as _e:
    print('MODEL SAVE FAILED:', _e, flush=True)

