#!/usr/bin/env python
"""Evaluation inputs of the organoid studies (module; used by the inference steps of methods/3_02_organoid_benchmark_devo.md, 3_03_organoid_benchmark_comparison_methods.md and 3_05_glioblastoma_organoids.md).

build_pair_zarr      2-frame zarr (source day -> target day) for one-step inference: up to 2,500 real cells per day
build_rollout_zarr   T-frame zarr for rollout: frame 0 holds real cells of the first day; later frames carry only the
                     conditioning of their day (their expression is overwritten by the model)
eval_pairs           the (source day, target day) pairs of a study: for a single study, every pair of consecutive days

The zarrs hold only label columns (stage = "organoid culture day <D>", species = human, disease = healthy, drug = none,
growth_factor = "unknown" for cond_mode unknown); the embeddings are resolved by devo.utils.get_test_data. The cells are stored
as counts and are converted to the model scale by organoid_common.to_model_space when they are read.
DEVO_ORG_EVAL_ALLCELLS=1 (set by the launchers of the five-fold benchmark) takes the cells from every cell of the study instead of
the test split, because a held-out study was never trained on; the zarr name then carries "_all".

Output folder: WORK/organoid_disease/organoid_test_zarrs/
"""
import os, sys, copy, shutil, argparse
from pathlib import Path

import numpy as np, pandas as pd, anndata as ad
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "code"))
from common.paths import WORK
import organoid_common as OC
from devo import utils

TESTZ_DIR = str(WORK / "organoid_disease" / "organoid_test_zarrs")
N_CELLS = 2500


def _load_test_adata(organ):
    """Load an organ's evaluation cells.

    Normally the TEST split: the HNOCA brain studies are what the models train on, so scoring
    them on training cells would be leakage.

    But a config that sets `split_key: None` has declared that it has no train/test distinction
    to respect -- the disease-atlas studies (the glioblastoma patients) were never trained on by
    any organoid model, so all their cells are used.
    """
    _ensure_registered(organ)
    cfg = copy.deepcopy(OC.ORGANOID_CONFIG[organ])
    if os.environ.get("DEVO_ORG_EVAL_ALLCELLS") == "1":
        # five-fold benchmark: the held-out fold is never trained on, so every cell is unseen; the test split would leave about 60
        # distinct source cells on the small HEOCA days, tiled to N_CELLS rows.
        cfg["split_key"] = None
    elif cfg.get("split_key") is not None:
        cfg["split_key"] = "test"
    return OC.load_organoid_adata(cfg)


def _stage_sub(adata, day, n, seed):
    rows = OC.stage_cell_indices(adata, day)
    if len(rows) == 0:
        return None
    if len(rows) > n:
        rows = np.sort(np.random.default_rng(seed).choice(rows, n, replace=False))
    return adata[rows].copy()


def _norm_tag():
    """Normalisation identity, baked into every cached zarr name."""
    # DEVO_ORG_EVAL_ALLCELLS=1 (five-fold benchmark): evaluation cells from EVERY cell of the study instead of the test split, so the
    # cached zarr name carries "_all" and can never be confused with a test-split zarr of the same pair.
    _all = "_all" if os.environ.get("DEVO_ORG_EVAL_ALLCELLS") == "1" else ""
    return ("n1e4" if OC.RAW_COUNT_MODE else "natlas") + _all


def pair_name(organ, d0, d1, cond_mode):
    return f"organoid_{organ}_d{d0}_d{d1}_{cond_mode}_{_norm_tag()}"


def _atomic_publish(tmp_name, name):
    """Rename a freshly built <tmp>.zarr onto <name>.zarr. Directory rename is atomic on one
    filesystem, so a concurrent reader sees either no zarr or a complete one -- never a
    half-written mix. If a peer published first, keep theirs and drop ours: the two are
    equivalent draws, and swapping a zarr a reader has already used would break the guarantee
    that a model and its baseline emit on the SAME source cells."""
    src, dst = f"{TESTZ_DIR}/{tmp_name}.zarr", f"{TESTZ_DIR}/{name}.zarr"
    if os.path.exists(dst):
        shutil.rmtree(src, ignore_errors=True)
        return
    try:
        os.rename(src, dst)
    except OSError:                      # peer won between the check and the rename
        shutil.rmtree(src, ignore_errors=True)


def build_pair_zarr(organ, d0, d1, cond_mode="unknown", n_cells=N_CELLS, force=False):
    name = pair_name(organ, d0, d1, cond_mode)
    zpath = f"{TESTZ_DIR}/{name}.zarr"
    if os.path.exists(zpath) and not force:
        return name
    _tmp = f".building_{name}_{os.getpid()}"
    a = _load_test_adata(organ)
    ct_col = a.uns["ct_col"]
    src = _stage_sub(a, d0, n_cells, seed=d0)
    tgt = _stage_sub(a, d1, n_cells, seed=d1 + 100000)
    if src is None or tgt is None:
        print(f"  SKIP {name}: missing stage (src={src is not None} tgt={tgt is not None})")
        return None
    s_stage, t_stage = OC.stage_label(d0), OC.stage_label(d1)
    src.obs["stage"] = s_stage
    tgt.obs["stage"] = t_stage
    combined = ad.concat([src, tgt])
    # Reindex to the 1925 filtered_genes model space. Gut organs' processed h5ads are
    # 3000-gene (superset); brain is already 1925. Order MUST match training gene order.
    genes = [str(g) for g in np.load(OC.GENE_LIST_PATH, allow_pickle=True)]
    miss = [g for g in genes if g not in set(combined.var_names)]
    if miss:
        raise ValueError(f"{organ}: {len(miss)} of 1925 model genes absent from h5ad, e.g. {miss[:3]}")
    combined = combined[:, genes].copy()
    combined.obs["species"] = "human"
    combined.obs["disease"] = "healthy"
    combined.obs["drug"] = "none"
    combined.obs["neigh_graph"] = "none"
    combined.obs["real_cell_type"] = combined.obs[ct_col].astype(str).values  # ORIGINAL casing
    if cond_mode == "unknown":
        combined.obs["growth_factor"] = "unknown"
    elif cond_mode == "known":
        combined.obs["growth_factor"] = combined.obs[ct_col].astype(str).values
    else:
        raise ValueError(cond_mode)
    combined.obs_names = pd.RangeIndex(combined.shape[0])
    os.makedirs(TESTZ_DIR, exist_ok=True)
    utils.create_test_zarr(
        data_=combined, output_dir=f"{TESTZ_DIR}/", output_name=_tmp,
        unique_stages=[s_stage, t_stage], batch_size=n_cells,
    )
    _atomic_publish(_tmp, name)
    print(f"  built {name}  (src {src.n_obs} / tgt {tgt.n_obs} cells)")
    return name


def adjacent_pairs(organ):
    days = OC.ORGANOID_CONFIG[organ]["training_days"]
    return [(days[i], days[i + 1]) for i in range(len(days) - 1)]


# Held-out timepoints of the pooled organs (in the atlas but NOT in the training-day list).
HELDOUT_DAYS = {
    "brain": [11, 15, 18, 26, 27, 32, 34, 46, 47, 60, 100, 101, 108, 109, 166, 168, 180, 190, 300],
    "intestine": [6, 14, 56, 59],
    "lung": [56],
    "pancreas": [14, 23, 28],
}


# STUDY-SCOPED organs. Every day after the first is a scoring target: this gives a one-step prediction at every
# transition and a rollout readout at every day.
for _sk, _sv in OC.KSWEEP_STUDIES.items():
    HELDOUT_DAYS[_sk] = list(_sv["days"][1:])
# studies of the five-fold benchmark: every day after the first is a scoring target, as for the single studies above.
for _sk in [s for f in OC.ORGANOID_FOLDS.values() for s in f]:
    HELDOUT_DAYS[_sk] = list(OC.ORGANOID_CONFIG[_sk]["training_days"][1:])


def heldout_pairs(organ):
    """(source = nearest preceding TRAINING day, target = held-out day). Predicts each
    unseen timepoint from the immediately preceding observed day."""
    tr = sorted(OC.ORGANOID_CONFIG[organ]["training_days"])
    out = []
    for d in _heldout_days(organ):
        prev = [t for t in tr if t < d]
        if prev:
            out.append((max(prev), d))
    return out


def eval_pairs(organ):
    """Pairs to evaluate. DEVO_ORG_PAIRS=heldout (default, held-out timepoints) or
    'adjacent' (unseen cells at trained timepoints — the weaker secondary test).

    DEVO_ORG_PAIRS_EXPLICIT overrides both with a literal "d0:d1,d0:d1,..." list."""
    ex = os.environ.get("DEVO_ORG_PAIRS_EXPLICIT", "").strip()
    if ex:
        pairs = [tuple(int(x) for x in p.split(":")) for p in ex.split(",") if p.strip()]
        chain = set(rollout_chain(organ))
        bad = [p for p in pairs for d in p if d not in chain]
        if bad:
            raise ValueError(f"DEVO_ORG_PAIRS_EXPLICIT day not in {organ} chain: {bad}")
        print(f"  [eval_pairs] explicit: {pairs}", flush=True)
        return pairs
    mode = os.environ.get("DEVO_ORG_PAIRS", "heldout").strip().lower()
    return heldout_pairs(organ) if mode == "heldout" else adjacent_pairs(organ)


def _ensure_registered(organ):
    """Register the D2 units on demand.

    organoid_common.register_d2() is not called at import (it opens the disease atlas). The d2_*
    units are not used by the figures of the paper.
    """
    if str(organ).startswith("d2_") and organ not in OC.ORGANOID_CONFIG:
        OC.register_d2()


def _heldout_days(organ):
    """Held-out days for an organ, from EITHER registry.

    This module keeps its own HELDOUT_DAYS (the pooled organs and the single studies);
    organoid_common keeps another, which holds dynamically registered units. Both are consulted,
    this module's first.
    """
    if organ in HELDOUT_DAYS:
        return HELDOUT_DAYS[organ]
    return OC.HELDOUT_DAYS.get(organ, [])


def rollout_chain(organ):
    """Full ordered day chain (training + held-out) for the autoregressive rollout."""
    _ensure_registered(organ)
    return sorted(set(OC.ORGANOID_CONFIG[organ]["training_days"]) | set(_heldout_days(organ)))


def build_rollout_zarr(organ, cond_mode="unknown", n_cells=N_CELLS, force=False,
                       days=None, name_suffix=""):
    """Build a T=len(rollout_chain) zarr for the organ. Frame 0 = real TEST cells at the
    first day (rollout start); later frames carry per-day conditioning (their expr is
    overwritten by the model at inference). Returns (zarr_name, days).

    days/name_suffix: roll out over a SUBSET of the chain (the launchers pass the chain from the
    start day ORG_ROLLOUT_START_DAY). name_suffix keeps each start day in its own zarr."""
    days = list(days) if days is not None else rollout_chain(organ)
    name = f"organoid_{organ}_rollout_{cond_mode}{name_suffix}_{_norm_tag()}"
    zpath = f"{TESTZ_DIR}/{name}.zarr"
    if os.path.exists(zpath) and not force:
        # Validate the cached zarr: `name` encodes the organ, cond_mode and the start-day suffix but
        # NOT the day list, so a zarr built for a different chain has the same path. Compare T and
        # rebuild on mismatch.
        try:
            import zarr as _z
            _T = _z.open(zpath, mode="r")["video"].shape[1]
        except Exception as e:
            print(f"  [cache] {name}: unreadable ({e}); rebuilding", flush=True)
            _T = None
        if _T == len(days):
            return name, days
        print(f"  [cache] {name}: cached T={_T} but chain has {len(days)} days -- REBUILDING",
              flush=True)
        shutil.rmtree(zpath, ignore_errors=True)
    a = _load_test_adata(organ)
    ct_col = a.uns["ct_col"]
    genes = [str(g) for g in np.load(OC.GENE_LIST_PATH, allow_pickle=True)]
    # EXTRAPOLATION (off by default; not used by the figures of the paper). Normally every chain day must have real test cells: a
    # missing day means the chain is misspecified and raising is right. But the D2 design asks the
    # model for days that were never measured -- a disease sampled once at d120 predicted forward
    # to d180 -- and those days have no cells by construction.
    #
    # DEVO_ORG_EXTRAP=1 fills such a frame with a COPY of frame 0 carrying the TARGET day's stage
    # label. That is sound because the model overwrites a later frame's expression at inference and
    # reads only its conditioning (stage/U, and species/disease/drug/growth_factor, all constant
    # here) -- which is already true of every later frame in an ordinary rollout. Frame 0 must
    # still be real: it is the source the prediction starts from. Off by default, so an ordinary
    # chain with a genuinely missing day still raises instead of silently inventing one.
    extrap = os.environ.get("DEVO_ORG_EXTRAP", "0") == "1"
    blocks, filled = [], []
    for i, d in enumerate(days):
        sub = _stage_sub(a, d, n_cells, seed=d)
        if sub is None:
            if i == 0:
                raise ValueError(f"{organ}: no test cells at the rollout START day {d}")
            if not extrap:
                raise ValueError(f"{organ}: no test cells at day {d} "
                                 f"(set DEVO_ORG_EXTRAP=1 to predict unmeasured days)")
            sub = blocks[0].copy(); filled.append(d)
        else:
            sub = sub[:, genes].copy()
        sub.obs["stage"] = OC.stage_label(d)
        blocks.append(sub)
    if filled:
        print(f"  [extrap] {len(filled)} unmeasured day(s) filled with frame-0 placeholders "
              f"(expression overwritten at inference): {filled}", flush=True)
    combined = ad.concat(blocks)
    combined.obs["species"] = "human"; combined.obs["disease"] = "healthy"
    combined.obs["drug"] = "none"; combined.obs["neigh_graph"] = "none"
    combined.obs["real_cell_type"] = combined.obs[ct_col].astype(str).values
    combined.obs["growth_factor"] = ("unknown" if cond_mode == "unknown"
                                     else combined.obs[ct_col].astype(str).values)
    combined.obs_names = pd.RangeIndex(combined.shape[0])
    os.makedirs(TESTZ_DIR, exist_ok=True)
    _tmp = f".building_{name}_{os.getpid()}"
    utils.create_test_zarr(data_=combined, output_dir=f"{TESTZ_DIR}/", output_name=_tmp,
                           unique_stages=[OC.stage_label(d) for d in days], batch_size=n_cells)
    _atomic_publish(_tmp, name)
    print(f"  built rollout zarr {name}  (T={len(days)} days)")
    return name, days


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--organ", required=True)
    ap.add_argument("--cond_mode", default="unknown")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    for d0, d1 in eval_pairs(args.organ):
        build_pair_zarr(args.organ, d0, d1, args.cond_mode, force=args.force)
    print("DONE build", args.organ)
