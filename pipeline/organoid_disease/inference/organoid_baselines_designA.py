#!/usr/bin/env python
"""Copy and Linear floors of the organoid five-fold benchmark (step 2 of methods/3_03_organoid_benchmark_comparison_methods.md).

  copy    the prediction is the source cells. No fit.
  dtlin   linear change of expression per day, fitted on the TRAINING studies of the fold that holds the study
          (every study of the other four folds plus the four train-only studies), then applied to the source
          cells of the held-out study with that study's own interval in days. The floor therefore sees the
          studies that the models of the fold were trained on and no day of the held-out study.

Both floors are emitted on the source cells that the models receive: frame 0 of the test zarr of the pair
(one-step) or of the rollout zarr (rollout), converted to log1p of counts scaled to 10,000.

Two linear emissions per target, one per metric resolution:
  dtlin...ct    each source cell is shifted by the slope of its own source cell type (label stored in the
                test zarr); a cell type without a slope uses the population slope
  dtlin...pop   every source cell is shifted by the population slope

Fit (`--fit`):
  global   (rollout, and the fallback of thr) per-gene least-squares slope of the pseudobulk on the absolute
           culture day, pooled over all days of the training studies; per cell type where the cell type has
           at least 2 distinct days
  thr<D>   (one-step; the paper uses thr15) mean of (pseudobulk change / interval) over all adjacent-day
           pairs of the training studies whose two endpoints both lie within D days of the endpoints of the
           predicted transition; if no pair qualifies, the global fit is used

Inputs
  organoid cache of every training study and day          (step 1 of methods/3_03_organoid_benchmark_comparison_methods.md, modules/organoid_cache.py)
  test zarrs of the held-out study, all cells basis        (built on demand by modules/organoid_make_testzarr.py;
                                                            requires DEVO_ORG_EVAL_ALLCELLS=1)
Outputs ($DEVO_PAPER_WORK/organoid_disease/fold/preds/, or ORG_PRED_DIR)
  one-step  pred_f5_copy_<study>_d<a>_d<b>_unknown.npy, pred_f5_dtlinthr15{ct,pop}_<study>_d<a>_d<b>_unknown.npy
  rollout   pred_f5_copy_<study>_d<t>_unknown.npy, pred_f5_dtlin{ct,pop}_<study>_d<t>_unknown.npy
  The copy files are also the source cells that the STATE and CellFlow inference scripts read.

Usage (environment of the launcher inference/fold_bl_run_floors.sh)
  python organoid_baselines_designA.py --study brain_pau --mode onestep --fit thr15
  python organoid_baselines_designA.py --study brain_pau --mode rollout
"""
import argparse
import os
import re
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "code"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "modules"))
from common.paths import WORK

import organoid_common as OC
import organoid_cache as OCache
import organoid_make_testzarr as MZ

PRED_DIR = os.environ.get("ORG_PRED_DIR", "").strip() or str(WORK / "organoid_disease" / "fold" / "preds")
MIN_FIT_DAYS = 2          # a slope needs >= 2 days
BASIS = os.environ.get("DEVO_ORG_REAL_BASIS", "all")
# prefix of every emitted prediction name; the five-fold benchmark uses f5_
_BLP = os.environ.get("DEVO_BL_PREFIX", "f5_")


def training_studies(held):
    """The studies that the models of the fold train on: every fold study outside the fold that holds `held`,
    plus the train-only studies (organoid_common.ORGANOID_FOLDS / ORGANOID_FOLD_TRAIN_ONLY)."""
    OC.merge_pending_ot(verbose=False)
    f = [v for v in OC.ORGANOID_FOLDS.values() if held in v]
    if len(f) != 1:
        raise ValueError(f"{held!r} is not in exactly one organoid fold")
    return sorted([x for v in OC.ORGANOID_FOLDS.values() for x in v if x not in f[0]] + list(OC.ORGANOID_FOLD_TRAIN_ONLY))


def _x_of(day):
    """The regressor value of a day: the culture day itself."""
    return float(day)


def fit_dt_slopes(held):
    """Per-gene expression change per day, from a least-squares fit of the pseudobulk on the ABSOLUTE day, pooled
    across the training studies. Returns (pop_slope [G], ct_slope {cell_type: [G]}).

    This is a regression on day, not the average of per-pair differences: the average would weight every
    adjacent pair equally, so pairs that are 1 or 2 days apart would dominate the estimate.
    """
    days_x, pop_y = [], []
    ct_x, ct_y = {}, {}
    n_pairs = 0
    for st in training_studies(held):
        for d in OC.study_days(st):
            try:
                c = OCache.load(st, d, BASIS)
            except FileNotFoundError:
                print(f"  [skip] no cache for {st} d{d}", flush=True)
                continue
            days_x.append(_x_of(d)); pop_y.append(c["pop"]); n_pairs += 1
            for i, ct in enumerate(c["ct_names"].tolist()):
                ct_x.setdefault(ct, []).append(_x_of(d))
                ct_y.setdefault(ct, []).append(c["pb"][i])
    if len(days_x) < 2:
        raise RuntimeError(f"no training days for {held} -- is the cache built?")
    pop = np.polyfit(np.array(days_x), np.vstack(pop_y), 1)[0]          # slope per day, [G]
    ct = {}
    for c, xs in ct_x.items():
        if len(set(xs)) >= MIN_FIT_DAYS:        # a slope needs >= 2 DISTINCT days
            ct[c] = np.polyfit(np.array(xs), np.vstack(ct_y[c]), 1)[0]
    print(f"  fit on {len(training_studies(held))} studies: {n_pairs} study-days, "
          f"{len(ct)} cell types with >= {MIN_FIT_DAYS} distinct days", flush=True)
    return pop, ct


def local_slopes(held, d0, d1, cap):
    """Velocities from the ADJACENT-day pairs of the training studies, restricted to the pairs that cover the same
    interval as the target transition d0 -> d1.

    The distance of a training pair x -> y is max(|x - d0|, |y - d1|): BOTH endpoints must be near the endpoints
    of the target. Every pair with a distance of at most `cap` days is averaged. Returns (None, {}) if no pair
    qualifies."""
    pop_c, ct_c = [], {}
    for st in training_studies(held):
        ds = OC.study_days(st)
        for x, y in zip(ds[:-1], ds[1:]):
            dist = max(abs(x - d0), abs(y - d1))
            if cap is not None and dist > cap:
                continue
            try:
                c0, c1 = OCache.load(st, x, BASIS), OCache.load(st, y, BASIS)
            except FileNotFoundError:
                continue
            dt = _x_of(y) - _x_of(x)
            pop_c.append((dist, (c1["pop"] - c0["pop"]) / dt))
            n0 = {c: i for i, c in enumerate(c0["ct_names"].tolist())}
            n1 = {c: i for i, c in enumerate(c1["ct_names"].tolist())}
            for ct in set(n0) & set(n1):
                ct_c.setdefault(ct, []).append(
                    (dist, (c1["pb"][n1[ct]] - c0["pb"][n0[ct]]) / dt))
    if not pop_c:
        return None, {}
    pop_c.sort(key=lambda z: z[0])
    pop = np.mean(np.vstack([v for _, v in pop_c]), axis=0)
    ct = {}
    for c, lst in ct_c.items():
        lst.sort(key=lambda z: z[0])
        ct[c] = np.mean(np.vstack([v for _, v in lst]), axis=0)
    return pop, ct


def parse_fit(spec):
    """'global' -> None; 'thr15' -> 15.0 (all training pairs whose two endpoints are within 15 days of the
    endpoints of the target)."""
    if spec == "global":
        return None
    m = re.fullmatch(r"thr(\d+)", spec)
    if not m:
        raise ValueError(f"bad --fit {spec}")
    return float(m.group(1))


def source_cells(zname):
    """The cells that the model is conditioned on: frame 0 of the test zarr, and their stored cell-type labels.
    The zarr holds raw counts; they are converted to log1p of counts scaled to 10,000, the unit of the model
    output and of the cache (the conversion leaves an already normalized matrix unchanged)."""
    import zarr
    z = zarr.open(f"{MZ.TESTZ_DIR}/{zname}.zarr", mode="r")
    X = np.asarray(z["video"][:, 0, :], dtype=np.float32)
    X = OC.to_model_space(X, where="baselines:source_cells")
    lab = np.asarray(z["real_cell_type"][:, 0]).astype(str)
    return X, lab


def emit(X, out):
    os.makedirs(os.path.dirname(out), exist_ok=True)
    np.save(out, X.astype(np.float32))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--study", required=True)
    ap.add_argument("--mode", required=True, choices=["onestep", "rollout"])
    ap.add_argument("--cond_mode", default="unknown")
    ap.add_argument("--fit", default="global", help="global | thr<D>")
    a = ap.parse_args()

    days = OC.study_days(a.study)
    CAP = parse_fit(a.fit)
    pop_sl, ct_sl = fit_dt_slopes(a.study)          # global fit; used as it is or as the fallback
    TAG = "dtlin" if a.fit == "global" else f"dtlin{a.fit}"
    os.makedirs(PRED_DIR, exist_ok=True)
    n_copy = n_lin = 0

    if a.mode == "onestep":
        # source = the real preceding day, as the model receives it
        for d0, d1 in MZ.eval_pairs(a.study):
            zname = MZ.build_pair_zarr(a.study, d0, d1, a.cond_mode)
            if zname is None:
                continue
            X, lab = source_cells(zname)
            emit(X, f"{PRED_DIR}/pred_{_BLP}copy_{a.study}_d{d0}_d{d1}_{a.cond_mode}.npy"); n_copy += 1
            dt = _x_of(d1) - _x_of(d0)
            if CAP is not None:
                lp, lc = local_slopes(a.study, d0, d1, CAP)
                pop_use, ct_use = (lp, lc) if lp is not None else (pop_sl, ct_sl)
            else:
                pop_use, ct_use = pop_sl, ct_sl
            # two emissions: per-cell-type metrics are read from the per-cell-type fit, population metrics from the pooled fit
            emit(X + np.vstack([ct_use.get(c, pop_use) for c in lab]) * dt,
                 f"{PRED_DIR}/pred_{_BLP}{TAG}ct_{a.study}_d{d0}_d{d1}_{a.cond_mode}.npy")
            emit(X + pop_use[None, :] * dt,
                 f"{PRED_DIR}/pred_{_BLP}{TAG}pop_{a.study}_d{d0}_d{d1}_{a.cond_mode}.npy"); n_lin += 1
    else:
        # rollout: the chain starts at the first day of the study and never sees a later real frame, so both floors
        # extrapolate from that one frame: copy stands still, dtlin moves with the global slope
        d0 = days[0]
        suffix = f"_from{d0}"
        zname, chain = MZ.build_rollout_zarr(a.study, a.cond_mode, days=days, name_suffix=suffix)
        print(f"  [source] {zname}  chain={days}", flush=True)
        X, lab = source_cells(zname)
        S = np.vstack([ct_sl.get(c, pop_sl) for c in lab])
        for t in days[1:]:
            emit(X, f"{PRED_DIR}/pred_{_BLP}copy_{a.study}_d{t}_{a.cond_mode}.npy"); n_copy += 1
            dt = _x_of(t) - _x_of(d0)
            emit(X + S * dt, f"{PRED_DIR}/pred_{_BLP}dtlinct_{a.study}_d{t}_{a.cond_mode}.npy")
            emit(X + pop_sl[None, :] * dt,
                 f"{PRED_DIR}/pred_{_BLP}dtlinpop_{a.study}_d{t}_{a.cond_mode}.npy"); n_lin += 1

    print(f"BASELINES_DONE {a.study} {a.mode}: copy={n_copy} dtlin={n_lin}")
    exp = len(list(MZ.eval_pairs(a.study))) if a.mode == "onestep" else len(days) - 1
    assert n_copy == exp and n_lin == exp, f"expected {exp} each, got {n_copy}/{n_lin}"


if __name__ == "__main__":
    main()
