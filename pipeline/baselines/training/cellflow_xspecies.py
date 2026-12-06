"""Training of CellFlow in gene space (CellFlow-gene) on the three species.

One flow-matching model (solver "otfm") is trained on the transitions between training frames of mouse, zebrafish and
human in the shared space of 1,925 genes. The condition is the developmental time of the target frame and a one-hot
species code. Held-out stages are predicted later by conditioning on their time, which lies between training frames.

Usage   python cellflow_xspecies.py <total_iterations> <chunk> 
        (the benchmark models: 300000 60000; a sweep checkpoint is written only at chunk boundaries)
Env     CF_PREFIX        name prefix of every file that the run writes
        CF_OUT_DIR       folder of the final checkpoint (default work/baselines/checkpoints/cellflow_ckpt)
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
Outputs <CF_SWEEP_DIR>/<CF_PREFIX>_it<N>_CellFlow.pkl, <CF_OUT_DIR>/<CF_PREFIX>_CellFlow.pkl, <CF_OUT_DIR>/<CF_PREFIX>_BEST_CellFlow.pkl
Step    1 of methods/2_09_baselines_cellflow.md (launched by training/run_cf_alnu_grid.sh -> training/run_cf_ablate.sh).

The paper uses the checkpoint at 180,000 iterations (<CF_PREFIX>_it180000). The `_BEST` file is selected by a probe on
two scored test pairs and is not used. The probes call `predict` with max_steps=20, throw=False (a truncated solve);
they only print a number during training and do not enter any reported result.
Cells of the three held-out mouse cell types are removed from the TARGET side of the training pairs only.
"""
import sys, os, time, numpy as np, pandas as pd, anndata as ad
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

import cellflow, anndata

TOTAL = int(sys.argv[1]) if len(sys.argv) > 1 else 500000
CHUNK = int(sys.argv[2]) if len(sys.argv) > 2 else 5000
BATCH = int(os.environ.get("CF_BATCH", 1024))   # env, not positional: the argv slots differ per script
# Species balance is a property of the step sampling, not of the pool size: TrainSampler.sample()
# draws the source distribution uniformly, and one source distribution is one value of the `split`
# covariate, so a species with more frame pairs gets more steps. CF_BALANCED=1 weights that draw
# (cf_balanced_sampler). CF_MAXC and CF_DISTS are read for compatibility and are not used below.
MAXC = int(os.environ.get("CF_MAXC", 2000))
# distinct checkpoint name per configuration
CF_PREFIX = os.environ.get("CF_PREFIX", "cf_gene_xsp")

# CF_OUT_DIR: where this run writes its checkpoint and BEST.
import os as _os_out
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

# Velocity-field architecture. The default (1024, 1024) is what the benchmark models use.
# CF_TUTORIAL_ARCH=1 switches to the settings of the CellFlow tutorial 201_zebrafish_continuous.
_ARCH = dict(condition_embedding_dim=256, hidden_dims=(1024, 1024), decoder_dims=(1024, 1024))
if _TUT:
    import functools as _ft
    from cellflow.utils import match_linear as _match_linear
    _ARCH = dict(condition_embedding_dim=256,
                 hidden_dims=[2048, 2048, 2048], decoder_dims=[4096, 4096, 4096],
                 condition_mode="deterministic", regularization=0.0,
                 pooling="attention_token", cond_output_dropout=0.9,
                 probability_path={"constant_noise": 0.5},
                 match_fn=_ft.partial(_match_linear))

CF_OUT_DIR = _os_out.environ.get("CF_OUT_DIR", str(bpaths.CKPT / "cellflow_ckpt"))
# CF_RANDOM_PAIRS=1: every ordered (i, j) with j > i, not just adjacent i -> i+1.
# Devo trains on random frame pairs. CellFlow conditions on a continuous target_time, so any gap is
# representable.
RANDOM_PAIRS = _os_out.environ.get("CF_RANDOM_PAIRS", "0") == "1"

_os_out.makedirs(CF_OUT_DIR, exist_ok=True)

BALANCED = os.environ.get("CF_BALANCED", "0") == "1"
# replicas per species so each ends up with CF_DISTS source distributions
_NDIST = int(os.environ.get("CF_DISTS", 36))

# per-species time range for normalization (fixed so held-out mouse maps consistently)
SP_RANGE = {"mouse": (3.5, 12.5), "zebrafish": (3.3, 24.0), "human": (12.0, 15.5)}
def tnorm(sp, t):
    """Per-species min-max, or the shared cross-species U when BASE_SHARED_U=1."""
    return _BC.u_of(sp, t)

# ---------------------------------------------------------------------------------------------
# CF_ORGANOID=1 (organoid pipeline; not used by the embryo benchmark): train on the 4 organoid organs instead of the 3 embryo species.
# The unit of grouping becomes the ORGAN; everything else (rp pairing, shared u, src-cond, arch)
# is unchanged, so an organoid run and an embryo run differ only in which cells they see.
#
# u comes from u_of_stage("human", <organoid stage string>) -- the SAME stage_U table Devo
# conditions on -- so "aligned u" is the identical coordinate for CellFlow and for Devo, and this
# is a like-for-like comparison rather than two separately-fitted time axes. u_of() is NOT usable
# here: it keys on (species, numeric time), and organoid day 7 is not embryonic day 7.
ORGANOID = os.environ.get("CF_ORGANOID", "0").strip() == "1"
_MAXPAIRS = int(os.environ.get("ORGANOID_MAXPAIRS", 120))
if ORGANOID:
    from baseline_data import ORGANOID_ORGANS as _UNITS_ORG, load_organoid_organ_frames
    _UNITS = list(_UNITS_ORG)
    if not _BC.SHARED_U:
        raise RuntimeError("CF_ORGANOID=1 requires BASE_SHARED_U=1 (organoid u comes from the "
                           "stage_U table; there is no per-organ min-max fallback)")
else:
    _UNITS = ["mouse", "zebrafish", "human"]

# ---------------------------------------------------------------------------------------------
# CF_LOO_HELD=<study> (organoid pipeline; not used by the embryo benchmark): leave-one-study-out. The other 7 brain studies are added as units, each its
# own day chain (the per-study OT builds that the corresponding Devo variant trains on). They keep the EMBRYO covariate schema
# (species one-hots + target u; an organoid cell is human), so a model trained on embryo data can be continued on them: CF_INIT=<pkl> copies the trained
# velocity-field parameters into the freshly prepared model. CF_LOO_EMBRYO=1 keeps the three embryo species in the data (80% organoid / 20% embryo step
# share, Devo's mix); CF_LOO_EMBRYO=0 trains on the 7 studies only.
LOO_HELD = os.environ.get("CF_LOO_HELD", "").strip()
_LOO_STUDIES = []
if LOO_HELD:
    assert not ORGANOID and _BC.SHARED_U and not _SRC_COND, "CF_LOO_HELD needs BASE_SHARED_U=1, BASE_SRC_COND=0 and CF_ORGANOID unset"
    import baseline_data as _BD
    from baseline_data import load_organoid_organ_frames
    _ALL8 = ["brain_bha", "brain_fio", "brain_fle", "brain_he", "brain_kan", "brain_pau", "brain_tre", "brain_uzq"]
    if LOO_HELD.startswith("fold"):
        # CF_LOO_HELD=fold<k> -> the training studies of fold k (all organs), from the builds that the Devo model of the fold trains on
        # (organoid_common.ORGANOID_FOLDS + ORGANOID_FOLD_TRAIN_ONLY). ORGANOID_CODE = folder that holds organoid_common.py.
        sys.path.insert(0, os.environ["ORGANOID_CODE"]); import organoid_common as _OC
        _fh = _OC.ORGANOID_FOLDS[int(LOO_HELD[4:])]
        _LOO_STUDIES = [x for v in _OC.ORGANOID_FOLDS.values() for x in v if x not in _fh] + list(_OC.ORGANOID_FOLD_TRAIN_ONLY)
        _ZD = os.environ["CF_LOO_ZARR_DIR"]          # folder of devo_organoid_<study>_ot_alltime_data.zarr (HVG-coupled builds)
    else:
        assert LOO_HELD in _ALL8, LOO_HELD
        _LOO_STUDIES = [k for k in _ALL8 if k != LOO_HELD]
        _ZD = os.environ["CF_LOO_ZARR_DIR"]          # folder of devo_organoid_<study>_ot_alltime_data.zarr (panel-coupled builds)
    for _k in _LOO_STUDIES:
        _BD.ORGANOID_ZARRS[_k] = f"{_ZD}/devo_organoid_{_k}_ot_alltime_data.zarr"
        assert os.path.isdir(_BD.ORGANOID_ZARRS[_k]), _BD.ORGANOID_ZARRS[_k]
    if os.environ.get("CF_LOO_EMBRYO", "1").strip() != "1":
        _UNITS = []
    _UNITS = _UNITS + _LOO_STUDIES
    print(f"[loo] held-out study {LOO_HELD}; units {_UNITS}", flush=True)


def _load_unit_frames(u):
    if u in _LOO_STUDIES:
        return load_organoid_organ_frames(u, None, unique_cells=True, max_unique=int(os.environ.get("ORGANOID_MAXC", 2000)))
    return (load_organoid_organ_frames(u, None, unique_cells=True,
                                      max_unique=int(os.environ.get("ORGANOID_MAXC", 2000)))
            if ORGANOID
            else load_otv4_species_frames(u, None, alltime=True, unique_cells=True))


def _u_of_frame(unit, f):
    """Shared developmental coordinate for one frame."""
    return _BC.u_of_stage("human", f["stage"]) if (ORGANOID or unit in _LOO_STUDIES) else tnorm(unit, f["time"])

# --- build cross-species training adata from adjacent frames ---
Xs, ctrl, tt, spc, split = [], [], [], [], []
st_ = []   # per-row SOURCE u
ho = []          # target-side held-out-CT flag, per row
ntr = 0
for sp in _UNITS:
    fr = _load_unit_frames(sp)                       # train frames, ALL cells
    _pairs = ([(i, j) for i in range(len(fr)) for j in range(i + 1, len(fr))] if RANDOM_PAIRS
              else [(i, i + 1) for i in range(len(fr) - 1)])
    if RANDOM_PAIRS:
        print(f"  {sp}: {len(_pairs)} ordered pairs (j>i) vs {len(fr)-1} adjacent", flush=True)
    if ORGANOID and _MAXPAIRS and len(_pairs) > _MAXPAIRS:
        # PAIR BUDGET. Pair count is QUADRATIC in frames, so brain (42 train frames -> 861 ordered
        # pairs) would supply 86% of all rows while lung (6 frames -> 15 pairs) supplies 1.5% --
        # versus Devo's organoid_all_at mix of 40/20/20/20. Uncorrected, that would make BOTH
        # baselines look bad on lung/pancreas for a reason that has nothing to do with the method.
        # Capping pairs per organ (not cells) keeps every frame represented and its cell diversity
        # intact; at 120 the mix is 46/31/17/6, with brain close to Devo's 40%. Lung cannot reach
        # 20% at any budget -- it only has 17k cells in total.
        _rs = np.random.RandomState(4242)
        _sel = np.sort(_rs.choice(len(_pairs), _MAXPAIRS, replace=False))
        _pairs = [_pairs[k] for k in _sel]
        print(f"  {sp}: pair budget -> {len(_pairs)} of the ordered pairs", flush=True)
    for i, j in _pairs:
        sX, tX = fr[i]["X"], fr[j]["X"]
        _ho_t = _ho_target_mask(sp, fr[j].get("ct"))
        tgt_tn = _u_of_frame(sp, fr[j])
        src_tn = _u_of_frame(sp, fr[i])     # BASE_SRC_COND: the pair's SOURCE stage
        for X, isc in [(sX, True), (tX, False)]:
            # held-out-CT rows are flagged, NOT dropped here: the PCA basis / VAE latent are fit
            # on the full pool below (those cells stay valid SOURCES); only the flow-matching
            # pairs are subset. Sources are never flagged -- target side only.
            _m = (np.zeros(X.shape[0], dtype=bool) if (isc or _ho_t.size == 0)
                  else _ho_t.astype(bool))
            ho += list(_m)
            Xs.append(X); ctrl += [isc] * X.shape[0]
            tt += [tgt_tn] * X.shape[0]; st_ += [src_tn] * X.shape[0]
            spc += [("human" if sp in _LOO_STUDIES else sp)] * X.shape[0]      # a LOO study is HUMAN for the species covariate; its `split` label keeps the study
            split += [(f"{sp}_{i}_{j}" if RANDOM_PAIRS else f"{sp}_{i}")] * X.shape[0]
        ntr += 1
X = np.vstack(Xs).astype(np.float32)
spc = np.array(spc)
obs = pd.DataFrame({"control": np.array(ctrl), "target_time": np.array(tt, np.float32),
                    "source_time": np.array(st_, np.float32),
                    "delta_time": (np.array(tt, np.float32) - np.array(st_, np.float32)),
                    # species as NUMERIC one-hot cols (CellFlow embeds numeric covariates as
                    # magnitudes; string sample_covariates crash in _check_shape)
                    **({f"og_{o}": (spc == o).astype(np.float32) for o in _UNITS} if ORGANOID
                       else {"sp_mouse": (spc == "mouse").astype(np.float32),
                             "sp_zebra": (spc == "zebrafish").astype(np.float32),
                             "sp_human": (spc == "human").astype(np.float32)}),
                    "species": spc, "split": np.array(split)})
_keep = ~np.asarray(ho, dtype=bool)
print(f"HELDOUT_CT target-side: {(~_keep).sum():,} of {len(_keep):,} rows dropped from TRAINING "
      f"(sources keep them; gene variant has no latent to protect)", flush=True)
adata = ad.AnnData(X=X[_keep], obs=obs[_keep].reset_index(drop=True))
print(f"train adata {adata.shape} | {ntr} transitions (3 species) | ctrl {obs['control'].sum()} | "
      f"species {pd.Series(spc).value_counts().to_dict()}", flush=True)

_PC = ({"time": ["target_time"], **{f"og{k}": [f"og_{o}"] for k, o in enumerate(_UNITS)}}
       if ORGANOID else
       {"time": ["target_time"], "spm": ["sp_mouse"], "spz": ["sp_zebra"], "sph": ["sp_human"]})
if _SRC_COND:
    _PC.update({"srct": ["source_time"], "dt": ["delta_time"]})
print(f"[cond] perturbation_covariates={sorted(_PC)}", flush=True)
cf = cellflow.model.CellFlow(adata, solver="otfm")
if LOO_HELD:
    # step share per unit: brain studies by chain length (number of sampled days), as Devo's loostudy variant; with embryo data 80% / 20% (6.67% per species)
    import cf_balanced_sampler as _BS
    _grp = {lab: (lab.rsplit("_", 2)[0]) for lab in set(split)}
    _nf = {k: len({lab for lab in set(split) if lab.rsplit("_", 2)[0] == k}) for k in set(_grp.values())}
    _days = {k: max(int(lab.rsplit("_", 1)[1]) for lab in set(split) if lab.rsplit("_", 2)[0] == k) + 1 for k in _LOO_STUDIES}
    _emb = [k for k in set(_grp.values()) if k not in _LOO_STUDIES]; _org = 0.8 if _emb else 1.0
    _gw = {k: _org * _days[k] / sum(_days.values()) for k in _LOO_STUDIES}; _gw.update({k: 0.2 / len(_emb) for k in _emb})
    print(f"[loo] days per study {_days}; group weights { {k: round(v, 4) for k, v in _gw.items()} }", flush=True)
    _BS.install_weighted(_grp, _gw)
elif BALANCED:
    # equal step share per species, by WEIGHTING the source-distribution draw rather than by
    # reshaping the data (see cf_balanced_sampler for why replicas were the wrong tool)
    import cf_balanced_sampler as _BS
    _BS.install({lab: lab.split("_")[0] for lab in set(split)})
cf.prepare_data(sample_rep="X", control_key="control",
                perturbation_covariates=_PC,
                split_covariates=["split"])
# Model seed (parameter initialisation). Unset -> 0, the default of the CellFlow API. The batch order
# and the step noise are seeded by CF_TRAIN_SEED through the local patch of CellFlow. The data pool is
# not sampled (all unique cells), so it does not depend on a seed.
_CF_SEED = int(os.environ.get("CF_SEED", "0"))
print(f"[seed] CF_SEED={_CF_SEED} (data seed fixed at 0)", flush=True)
cf.prepare_model(**_ARCH, seed=_CF_SEED)
_CF_INIT = os.environ.get("CF_INIT", "").strip()
if _CF_INIT:
    # FINETUNE: start from the parameters of a trained model (same architecture, same covariates). CellFlow has no resume path, so the trained
    # velocity-field parameters are copied into the freshly prepared train state; the optimiser state starts new.
    import jax as _jx
    _old = cellflow.model.CellFlow.load(_CF_INIT)
    _a, _b = _jx.tree_util.tree_leaves(_old.solver.vf_state.params), _jx.tree_util.tree_leaves(cf.solver.vf_state.params)
    assert len(_a) == len(_b) and all(x.shape == y.shape for x, y in zip(_a, _b)), "CF_INIT: parameter tree differs from the prepared model"
    assert _jx.tree_util.tree_structure(_old.solver.vf_state.params) == _jx.tree_util.tree_structure(cf.solver.vf_state.params)
    cf.solver.vf_state = cf.solver.vf_state.replace(params=_old.solver.vf_state.params)
    cf.solver.vf_state_inference = cf.solver.vf_state_inference.replace(params=_old.solver.vf_state_inference.params)
    cf.solver._is_trained = True
    print(f"[init] parameters copied from {_CF_INIT} ({len(_a)} arrays, {sum(int(np.prod(x.shape)) for x in _a):,} values)", flush=True)
    del _old

# --- held-out mouse probes (target NOT in training frames) ---
def real_target(stage):
    a = anndata.read_h5ad(bpaths.atlas_h5ad("mouse", stage), "r").to_memory()
    return (a.X.toarray() if hasattr(a.X, "toarray") else np.asarray(a.X)).astype(np.float32)

def predict_target(stage_tgt, stage_src, cf):
    src, _, _ = load_stage(stage_src, 3000)
    sad = ad.AnnData(X=src.astype(np.float32),
                     obs=pd.DataFrame({"control": True, "target_time": np.float32(tnorm("mouse", stage_time(stage_tgt))),
                     # BASE_SRC_COND: inference must supply the SAME covariates training declared,
                     # or CellFlow conditions on a vector it was not fitted with.
                     **({"source_time": np.float32(tnorm("mouse", stage_time(stage_src))),
                         "delta_time": np.float32(tnorm("mouse", stage_time(stage_tgt)) - tnorm("mouse", stage_time(stage_src)))} if _SRC_COND else {}),
                                       "sp_mouse": np.float32(1.0), "sp_zebra": np.float32(0.0), "sp_human": np.float32(0.0),
                                       "species": "mouse", "split": "mouse_0"},
                                      index=[str(i) for i in range(len(src))]))
    pred = cf.predict(sad, sample_rep="X", covariate_data=sad.obs, max_steps=20, throw=False)
    return next(iter(pred.values())).astype(np.float32), src

def deltacorr(stage_tgt, stage_src, cf):
    P, src = predict_target(stage_tgt, stage_src, cf)
    R = real_target(stage_tgt)
    real_d = R.mean(0) - src.mean(0); pred_d = P.mean(0) - src.mean(0)
    m = (np.std(real_d) > 0) & (np.std(pred_d) > 0)
    return (np.corrcoef(pred_d, real_d)[0, 1] if m else float("nan"))

PROBES = [("E8.25", "E8.0"), ("E13.5", "E12.5")]
# The probes are mouse stage pairs and use the embryo covariates; they are skipped in the organoid modes.
if ORGANOID or LOO_HELD:
    PROBES = []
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
    _m = float(np.nanmean(_sc)) if _sc else float("nan")   # no probes in organoid mode
    print(f"PROBE_MEAN,{done},{_m:.4f}", flush=True)
    # CF_SWEEP_EVERY: write a checkpoint every N iterations (the paper uses the one at 180,000).
    _SW = int(os.environ.get("CF_SWEEP_EVERY", 0))
    # CF_SWEEP_ONLY: comma list of iterations; when set, only these stamps are written (a stamp is ~25 GB, it embeds the training data)
    _SO = [int(x) for x in os.environ.get("CF_SWEEP_ONLY", "").split(",") if x]
    if _SW and done % _SW == 0 and (not _SO or done in _SO):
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
print("CELLFLOW_XSPECIES_DONE", flush=True)

# --- save the trained model (final iterate) ---
import os as _os
_os.makedirs(CF_OUT_DIR, exist_ok=True)
try:
    if _os.environ.get('CF_SKIP_FINAL', '0') == '1':      # the last stamp of the sweep already holds the final weights
        raise SystemExit(0)
    cf.save(CF_OUT_DIR, file_prefix=CF_PREFIX, overwrite=True)
    print(f'saved model -> {CF_OUT_DIR}/{CF_PREFIX}', flush=True)
except Exception as _e:
    print('MODEL SAVE FAILED:', _e, flush=True)

