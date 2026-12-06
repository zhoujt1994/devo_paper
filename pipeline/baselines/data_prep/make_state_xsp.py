"""Build the STATE training h5ad from the training zarrs (data preparation; step 1 of methods/2_10_baselines_state.md).

The benchmark arms use two calls of this script, both with STATE_ALLTIME=1 (train-split frames of the "alltime"
zarrs, unique cells per frame, held-out mouse cell types removed on the target side):
  adjacent pairs   STATE_ALLTIME=1 STATE_OUT=<state_data>/state_xsp_at          (427,517 rows; source of the SE cache)
  all j>i pairs    STATE_ALLTIME=1 STATE_RANDOM_PAIRS=1 STATE_OUT=<state_data>/state_xsp_rp   (2,216,471 rows)
Inputs   work/embryo/zarr/devo_<species>_ot_alltime_data.zarr, work/embryo/datasets/mouse_data/ (gene names, held-out sources)
Outputs  <STATE_OUT>/data/dev.h5ad (X and obsm['X_hvg'] = log-normalised expression, obs perturbation / cell_type / batch),
         <STATE_OUT>/pert_features.pt, <STATE_OUT>/config.toml, <STATE_OUT>/infer/<target>.h5ad
The perturbation features and the [zeroshot] entry that this script writes are replaced by state_recondition.py (step 3).

Notes of the original script
----------------------------
Build CROSS-SPECIES STATE data matching CellFlow/our model EXACTLY: ALL species (incl mouse)
from the otv4 ZARR via load_otv4_species_frames at MAXC=2000/seed=0 (identical cells to cf_common).
Mouse cell_type mapped to "E<time>" so it aligns with the load_stage held-out inference naming.
pert = target stage featurized by per-species-NORMALIZED time (Fourier); batch = species."""
import sys, os, numpy as np, pandas as pd, anndata as ad, torch
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "lib"))
import bpaths
# Folder of the STATE data builds (work/baselines/state_data/; override with STATE_DATA_ROOT).
SD = os.environ.get("STATE_DATA_ROOT", str(bpaths.BL / "state_data"))
from baseline_data import (load_stage, load_otv4_species_frames, load_raw_species_frames,
                           stage_time, HELDOUT_PAIRS, OTV4_FRAMES, species_caps)
import baseline_cond as _BC
_SRC_COND = _BC.SRC_COND
print(f"[cond] {_BC.describe()}", flush=True)

# STATE_BALANCED=1 equalises TOTAL cells per species instead of letting the pool follow frame
# counts (which gave mouse 52% / zebrafish 39% / human 9%). Devo balances species, so the
# unbalanced pool was a training-composition confound in every Devo-vs-STATE comparison.
# STATE_OUT redirects the build so the released unbalanced data stays intact for comparison.
BALANCED = os.environ.get("STATE_BALANCED", "0") == "1"
# STATE_ALLCELLS=1: keep EVERY unique cell instead of capping trajectory rows per species.
#
# The zarr's 400000 rows are OT TRAJECTORIES, not cells -- the same real cell recurs in many of
# them, and early stages are tiny embryos (mouse frame 1 has 67 distinct cells in 400000 rows,
# 5970x duplication). Capping rows to equalise species therefore threw away almost all of the
# real diversity to fix a balance problem that belongs in the SAMPLER. With STATE_STEP_BALANCE=1
# the sampler equalises each species' share of TRAINING STEPS, so the pool no longer has to be
# equal-sized and every cell can stay in. Same split of responsibilities as CellFlow
# (cf_balanced_sampler.py) -- pool whole, steps balanced.
ALLCELLS = os.environ.get("STATE_ALLCELLS", "0") == "1"
# STATE_RAWATLAS=1: read the RAW per-stage h5ads instead of the OT zarr. The zarr is capped at
# ~20000 cells/stage, so mouse E11.5 contributes 19696 of 455124 real cells (4%) and mouse overall
# is 11% of the atlas -- STATE_ALLCELLS alone only recovers all of THAT, not all of the data.
# Safe for STATE because it pairs control/perturbed at random and never reads our OT coupling.
RAWATLAS = os.environ.get("STATE_RAWATLAS", "0") == "1"
# STATE_ALLTIME=1: read the ALLTIME zarr's TRAIN-split frames -- Devo's own source. The otv4 and
# alltime zarrs list the same 13/10/3 train stages but were sampled INDEPENDENTLY and are not the
# same cells (mouse E9.5, 40k rows: 15,379 unique in otv4 vs 16,279 in alltime, only 12,744
# shared), so a baseline built from otv4 was never trained on Devo's data.
ALLTIME = os.environ.get("STATE_ALLTIME", "0") == "1"
# STATE_RANDOM_PAIRS=1: emit EVERY ordered (i, j) pair with j > i instead of adjacent i -> i+1 only.
#
# Devo trains with random_frame_pairs -- "for each trajectory pick T-1 (i, j) pairs uniformly with
# j > i so the Delta-u signal spans the full trajectory range, breaking the 'Delta-U = stage-pair
# label' shortcut". The baselines were adjacent-only, which this project has already measured as
# the thing that degrades rollout ("PAIRING (not SS) drives rollout; adjacent is the killer").
# Materialising all pairs is the analogue for a fixed dataset: the samplers then draw across pairs
# each epoch, so a model sees many Delta-t rather than one.
#
# Neither architecture forbids it -- CellFlow conditions on continuous target_time and STATE's pert
# features are 5-dim FOURIER time encodings (verified: tfeat(tnorm(t)) reproduces every stored
# label), so any (i, j) gap is representable.
RANDOM_PAIRS = os.environ.get("STATE_RANDOM_PAIRS", "0") == "1"

# STATE_ORGANOID=1: build from the 4 ORGANOID organs instead of the 3 embryo
# species. The unit of grouping becomes the ORGAN and time becomes the organoid culture DAY, whose
# shared coordinate comes from the SAME stage_U table Devo conditions on (u_of_stage("human", ...)),
# so CellFlow, STATE and Devo all read one developmental axis rather than three fitted ones.
# u_of() is NOT usable here: it keys on (species, numeric time), and organoid day 7 is not
# embryonic day 7.
ORGANOID = os.environ.get("STATE_ORGANOID", "0") == "1"
_MAXPAIRS = int(os.environ.get("ORGANOID_MAXPAIRS", 120))
# Held-out CELL TYPES. otv4 is CT-clean by construction; ALLTIME deliberately retains them
# (mask_heldout=False, because the same zarr feeds the eval) -- 39,799 mouse rows. Devo filters
# them in the dataloader via DEVO_HELDOUT_CT, so an alltime-sourced baseline MUST do the same or
# it trains on cells Devo never generates.
#
# Two properties copied from devo/train_utils.py and neither is optional:
#   TARGET SIDE ONLY -- a held-out CT may still appear as a SOURCE (that keeps trajectories intact
#     and is not what the zero-shot claim is about); it is only never GENERATED.
#   MOUSE-SCOPED     -- zebrafish has its OWN cell type named 'hindbrain' (46,804 rows at
#     hpf10/hpf14). A bare string match would silently delete zebrafish training data that was
#     never held out and confound every cross-species comparison.
HELDOUT_CTS = {"first heart field", "forebrain/midbrain", "hindbrain"}
HELDOUT_CT_SPECIES = os.environ.get("STATE_HELDOUT_CT_SPECIES", "mouse")
# STATE_HOCT_OBSERVE=1 is the matched CONTROL: tally what WOULD be dropped, drop nothing. So
# "the filter fires" is a comparison of two runs through ONE code path.
HOCT_OBSERVE = os.environ.get("STATE_HOCT_OBSERVE", "0") == "1"
# STATE_HOCT_BOTH=1 removes held-out CTs from BOTH roles instead of the target side only. Devo
# keeps them as sources, so target-side-only is the MATCHED setting; both-sides is stricter and
# costs STATE a little source context Devo still has.
HOCT_BOTH = os.environ.get("STATE_HOCT_BOTH", "0") == "1"
OUT = os.environ.get("STATE_OUT", f"{SD}/state_xsp")
os.makedirs(f"{OUT}/data", exist_ok=True); os.makedirs(f"{OUT}/infer", exist_ok=True)
MAXC = 2000   # == cf_common (identical cells)
# alltime=False here: this builder reads the otv4 zarrs, not the alltime ones, so the frame counts
# (and therefore the caps) differ from the CellFlow side.
_CAPS = species_caps(int(os.environ.get("STATE_PER_SPECIES", 26000)), alltime=False, per_unit="transition") if BALANCED else None
SP_RANGE = {"mouse": (3.5, 12.5), "zebrafish": (3.3, 24.0), "human": (12.0, 15.5)}
def tnorm(sp, t):
    """Per-species min-max, or the shared cross-species U when BASE_SHARED_U=1.
    Routed through baseline_cond so CellFlow and STATE cannot drift apart on the
    definition of developmental time."""
    return _BC.u_of(sp, t)
def tfeat(u): return [u, np.sin(u), np.cos(u), np.sin(2*u), np.cos(2*u)]


def tfeat_pair(u_t, u_s):
    """Perturbation feature for one (source -> target) transition.

    STATE keys features by perturbation LABEL, so a target-only label ("to_E9.5") has nowhere to
    put the source and the same label must serve every source that reaches that target. Under
    RANDOM pairs that is under-determined: predicting E9.5 from E8.0 and from E3.5 carried the
    identical condition. With BASE_SRC_COND the label becomes "<source>_to_<target>" and the
    feature gains the source coordinate and the signed step, matching what the model is told.
    """
    return tfeat(u_t) + ([float(u_s), float(u_t - u_s)] if _SRC_COND else [])


_FEATDIM = 7 if _SRC_COND else 5
def mct(t):  # mouse frame time -> "E<t>" to match load_stage held-out naming (E3.5, E8.0, ...)
    return f"E{t:g}"

def plain_idx(a, vn):
    a.obs.index = pd.Index([str(i) for i in range(a.n_obs)]).astype(object)
    a.var.index = pd.Index(list(vn)).astype(object)
    return a

VN = load_stage("E4.5", 5)[2]   # real gene symbols (same 1925 order)
Xs, pert, ct, batch = [], [], [], []
_HOCT = {"seen": 0, "dropped": 0}
feat = {"control": ([0.0] if os.environ.get("STATE_ORGANOID","0")=="1" else [0.0]*_FEATDIM)}
_UNITS = (list(__import__("baseline_data").ORGANOID_ORGANS) if ORGANOID
          else ["mouse", "zebrafish", "human"])
for sp in _UNITS:
    if ORGANOID:
        from baseline_data import load_organoid_organ_frames
        fr = load_organoid_organ_frames(sp, None, split="train", unique_cells=True,
                                        max_unique=int(os.environ.get("ORGANOID_MAXC", 2000)))
        print(f"  {sp}: ORGANOID train frames, unique cells = {[len(f['X']) for f in fr]} "
              f"(total {sum(len(f['X']) for f in fr):,})", flush=True)
    elif ALLTIME:
        fr = load_otv4_species_frames(sp, None, split="train", alltime=True, unique_cells=True)
        print(f"  {sp}: ALLTIME train frames, unique cells = {[len(f['X']) for f in fr]} "
              f"(total {sum(len(f['X']) for f in fr):,})", flush=True)
    elif RAWATLAS:
        fr = load_raw_species_frames(sp)
        print(f"  {sp}: RAW atlas cells per frame = {[len(f['X']) for f in fr]} "
              f"(total {sum(len(f['X']) for f in fr):,})", flush=True)
    elif ALLCELLS:
        # no row cap, then dedup to real cells (unique_cells=True)
        fr = load_otv4_species_frames(sp, None, seed=0, unique_cells=True)
        print(f"  {sp}: unique cells per frame = {[len(f['X']) for f in fr]}", flush=True)
    else:
        fr = load_otv4_species_frames(sp, _CAPS[sp] if BALANCED else MAXC, seed=0)   # SAME source+cells as cf_common
    _pairs = ([(i, j) for i in range(len(fr)) for j in range(i + 1, len(fr))] if RANDOM_PAIRS
              else [(i, i + 1) for i in range(len(fr) - 1)])
    if RANDOM_PAIRS:
        print(f"  {sp}: {len(_pairs)} ordered pairs (j>i), vs {len(fr)-1} adjacent", flush=True)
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
        if sp == "mouse":   # frame i == OTV4_FRAMES[i] (canonical E-stage string, matches load_stage infer)
            cs = OTV4_FRAMES[i]
            p = (f"{OTV4_FRAMES[i]}_to_{OTV4_FRAMES[j]}" if _SRC_COND
                 else f"to_{OTV4_FRAMES[j]}")
        else:
            cs = f"{sp}_{i}"
            p = (f"to_{sp}_{j}" if ORGANOID           # tgt mode: target-only label
                 else (f"{sp}_{i}_to_{sp}_{j}" if _SRC_COND else f"to_{sp}_{j}"))
        # ORGANOID uses the SHIPPED fig2 conditioning: 1-dim BARE SCALAR of the TARGET u only
        # (state_recondition.py STATE_COND_MODE=tgt, STATE_FEAT=u), NOT the Fourier pair encoding.
        # The benchmark arms are state_expr_nc_tgt -- aligned u, TARGET-u only. The harmonics were measured to carry almost
        # nothing (u spans 0.07-0.64 rad, effective rank 2 of 5) and source/delta u costs T2roll.
        # The first organoid build used the 7-dim Fourier + src encoding and matched NEITHER arm.
        feat[p] = ([float(_BC.u_of_stage("human", fr[j]["stage"]))] if ORGANOID
                   else tfeat_pair(tnorm(sp, fr[j]["time"]), tnorm(sp, fr[i]["time"])))
        sCT, tCT = fr[i].get("ct"), fr[j].get("ct")
        for X, CTv, pv in [(sX, sCT, "control"), (tX, tCT, p)]:
            # target side only: pv != "control"
            if (pv != "control" or HOCT_BOTH) and sp == HELDOUT_CT_SPECIES and CTv is not None:
                low = np.char.lower(np.asarray(CTv, dtype=str))
                drop = np.isin(low, sorted(HELDOUT_CTS))
                _HOCT["seen"] += int(drop.sum())
                if not HOCT_OBSERVE and drop.any():
                    X = X[~drop]
                    _HOCT["dropped"] += int(drop.sum())
            Xs.append(X); n = X.shape[0]; pert += [pv]*n; ct += [cs]*n; batch += [sp]*n

print(f"HELDOUT_CT ({HELDOUT_CT_SPECIES}, target side): seen={_HOCT['seen']:,} "
      f"dropped={_HOCT['dropped']:,} observe_only={HOCT_OBSERVE}", flush=True)
X = np.vstack(Xs).astype(np.float32)
obs = pd.DataFrame({"perturbation": pd.Categorical(pert), "cell_type": pd.Categorical(ct),
                    "batch": pd.Categorical(batch)})
a = ad.AnnData(X=X, obs=obs); a.obsm["X_hvg"] = X.copy(); plain_idx(a, VN)
a.write(f"{OUT}/data/dev.h5ad")
print(f"train {a.shape} | {a.obs['perturbation'].nunique()} perts | {a.obs['cell_type'].nunique()} cts | "
      f"batches {a.obs['batch'].value_counts().to_dict()}")
print("mouse cts:", sorted([c for c in a.obs['cell_type'].unique() if c.startswith('E')]))

# ---------------------------------------------------------------------------------------------
# INFER h5ads. For ORGANOID the held-out sources are read straight out of the TEST PAIR ZARRS that
# organoid_analyze scores against, so STATE sees the IDENTICAL 2,500 source cells as Devo and every
# baseline -- the comparison is paired cell-for-cell rather than merely same-day. Re-drawing them
# here from the atlas would silently unpair it.
if ORGANOID:
    import zarr as _zarr, glob as _glob, re as _re
    _TZ = os.environ.get("BL_ORGANOID_TEST_ZARR", str(bpaths.WORK / "organoid" / "test_zarrs"))
    _n_inf = 0
    for _organ in _UNITS:
        for _zp in sorted(_glob.glob(f"{_TZ}/organoid_{_organ}_d*_d*_unknown.zarr")):
            _m = _re.search(r"_d([0-9.]+)_d([0-9.]+)_unknown", _zp)
            if not _m:
                continue
            _d0, _d1 = _m.group(1), _m.group(2)
            _z = _zarr.open_group(_zp, mode="r")
            _st = [x.decode() if isinstance(x, bytes) else x for x in np.asarray(_z["stage"][0])]
            _sX = np.asarray(_z["video"][:, 0, :], dtype=np.float32)      # frame 0 = SOURCE
            _p = f"to_{_organ}_{_d1}"                       # tgt mode
            feat[_p] = [float(_BC.u_of_stage("human", _st[1]))]
            _io = pd.DataFrame({"perturbation": pd.Categorical([_p]*len(_sX)),
                                "cell_type": pd.Categorical([f"{_organ}_{_d0}"]*len(_sX)),
                                "batch": pd.Categorical([_organ]*len(_sX))})
            _ia = ad.AnnData(X=_sX, obs=_io); _ia.obsm["X_hvg"] = _sX.copy(); plain_idx(_ia, VN)
            _ia.write(f"{OUT}/infer/{_organ}_d{_d0}_d{_d1}.h5ad")
            _n_inf += 1
    print(f"ORGANOID: wrote {_n_inf} infer h5ads from the test pair zarrs", flush=True)

# held-out mouse infer h5ads (source from load_stage; matches cf_common infer)
for tgt, src in ([] if ORGANOID else HELDOUT_PAIRS):
    p = (f"{src}_to_{tgt}" if _SRC_COND else f"to_{tgt}")
    feat[p] = tfeat_pair(tnorm("mouse", stage_time(tgt)), tnorm("mouse", stage_time(src)))
    sX, _, vn = load_stage(src, 3000)   # cf_common uses 3000 held-out source cells
    io = pd.DataFrame({"perturbation": pd.Categorical([p]*len(sX)),
                       "cell_type": pd.Categorical([src]*len(sX)), "batch": pd.Categorical(["mouse"]*len(sX))})
    ia = ad.AnnData(X=sX.astype(np.float32), obs=io); ia.obsm["X_hvg"] = sX.copy(); plain_idx(ia, vn)
    ia.write(f"{OUT}/infer/{tgt}.h5ad")

# val cell_type: E7.5 is meaningless in an organoid build; use one real organoid source group.
_VAL_CT = (sorted(a.obs["cell_type"].astype(str).unique())[0] if ORGANOID else None)
torch.save({k: torch.tensor(v, dtype=torch.float32) for k, v in feat.items()}, f"{OUT}/pert_features.pt")
open(f"{OUT}/config.toml", "w").write(
    f'[datasets]\ndev = "{OUT}/data"\n\n[training]\ndev = "train"\n\n[zeroshot]\n'
    + (f'"dev.{_VAL_CT}" = "val"\n' if _VAL_CT else '"dev.E7.5" = "val"\n') + '\n[fewshot]\n')
print(f"wrote pert_features.pt ({len(feat)} perts), "
      f"config.toml (val={_VAL_CT or 'E7.5'}), "
      f"{0 if ORGANOID else len(HELDOUT_PAIRS)} embryo infer h5ads")
