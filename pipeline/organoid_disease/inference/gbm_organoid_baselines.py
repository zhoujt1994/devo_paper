#!/usr/bin/env python
"""Copy and Linear predictions for the glioblastoma organoids (step 7 of methods/3_05_glioblastoma_organoids.md; called by run_d1_base2.sh).

Same construction as the floors of the five-fold benchmark (inference/organoid_baselines_designA.py), with the fit set and
the fit windows of the glioblastoma analysis. One step only: each patient has one transition.

  copy    the prediction is the source cells.
  dtlin   linear change of expression per day, fitted on the healthy brain organoid studies that the organoid model was
          trained on (15 studies: the 17 brain studies minus the two in DEVO_ALLSTUDY_HOLDOUT, default
          brain_xia,brain_tru), applied to the source cells of the patient with the patient's own interval in days.

Two emissions per fit: `...ct` shifts each source cell by the slope of its own cell type (label stored in the test zarr; a
cell type without a slope uses the population slope), `...pop` shifts every cell by the population slope.

Fit (`--fit`), tag of the output:
  global   dtlin        least-squares slope of the pseudobulk on the absolute culture day, over all days of the fit studies
  thr<D>   dtlinthr<D>  mean of (pseudobulk change / interval) over the adjacent-day pairs of the fit studies whose two
                        endpoints both lie within D days of the endpoints of the predicted transition
  tgt<D>   dtlintgt<D>  the same over the pairs with an endpoint within D days of the predicted target day
  If no pair qualifies, the global fit is used.

Inputs   organoid cache of the fit studies (modules/organoid_cache.py, basis from DEVO_ORG_REAL_BASIS, default all)
         test zarr of the pair (modules/organoid_make_testzarr.py; pair from DEVO_ORG_PAIRS_EXPLICIT)
Outputs  $ORG_PRED_DIR/pred_copy_<study>_d<a>_d<b>_unknown.npy, pred_<tag>ct_..., pred_<tag>pop_...

    python inference/gbm_organoid_baselines.py --study gbm_8165C --fit global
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

PRED_DIR = os.environ.get("ORG_PRED_DIR", "").strip() or str(WORK / "organoid_disease" / "gbm" / "preds")
MIN_FIT_DAYS = 2          # a slope needs >= 2 days
BASIS = os.environ.get("DEVO_ORG_REAL_BASIS", "all")


def training_studies(held):
    """The studies that the organoid model was trained on, which the linear fit must use: the registered brain studies
    (17) minus the studies in DEVO_ALLSTUDY_HOLDOUT (default brain_xia,brain_tru), minus `held` if it is one of them."""
    mode = os.environ.get("DEVO_BASELINE_FITSET", "allstudy15").strip()
    if mode != "allstudy15":
        raise ValueError(f"DEVO_BASELINE_FITSET must be allstudy15, got {mode!r}")
    OC.merge_pending_ot(verbose=False)
    holdout = {x for x in os.environ.get("DEVO_ALLSTUDY_HOLDOUT", "brain_xia,brain_tru").split(",")
               if x.strip()}
    reg = [k for k, v in OC.KSWEEP_STUDIES.items() if v.get("organ") == "brain"]
    reg += [k for k in getattr(OC, "BRAIN_STUDIES_PENDING_OT", {}) if k.startswith("brain_")]
    fit = sorted({k for k in reg if k not in holdout and k != held})
    if not fit:
        raise ValueError(f"empty fit set for {held!r} (holdout={holdout})")
    return fit


def _x_of(day):
    """The regressor value of a day: the culture day itself."""
    return float(day)


def fit_dt_slopes(held):
    """Per-gene expression change per day, from a least-squares fit of the pseudobulk on the ABSOLUTE day, pooled
    across the fit studies. Returns (pop_slope [G], ct_slope {cell_type: [G]})."""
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


def local_slopes(held, d0, d1, k, cap=None, metric="ends"):
    """Velocities from the ADJACENT-day pairs of the fit studies, restricted to the pairs near the predicted transition
    d0 -> d1. metric "ends": distance max(|x - d0|, |y - d1|) (both endpoints near the endpoints of the target);
    metric "tgt": distance min(|x - d1|, |y - d1|) (an endpoint near the target day). Pairs with a distance above `cap`
    are dropped; `k` = None averages all remaining pairs. Returns (None, {}) if no pair qualifies."""
    pop_c, ct_c = [], {}
    for st in training_studies(held):
        ds = OC.study_days(st)
        for x, y in zip(ds[:-1], ds[1:]):
            if metric == "ends":            # both endpoints match the target's endpoints
                dist = max(abs(x - d0), abs(y - d1))
            elif metric == "tgt":           # fig2-style: distance to the TARGET day being predicted
                dist = min(abs(x - d1), abs(y - d1))
            else:
                raise ValueError(metric)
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
    n = len(pop_c) if k is None else k            # k=None + cap => ALL pairs inside the threshold
    pop = np.mean(np.vstack([v for _, v in pop_c[:n]]), axis=0)
    ct = {}
    for c, lst in ct_c.items():
        lst.sort(key=lambda z: z[0])
        ct[c] = np.mean(np.vstack([v for _, v in lst[:(len(lst) if k is None else k)]]), axis=0)
    return pop, ct


def parse_fit(spec):
    """'global' -> (None, None, "ends"); 'thr15' -> (None, 15.0, "ends"); 'tgt15' -> (None, 15.0, "tgt")."""
    if spec == "global":
        return None, None, "ends"
    m = re.fullmatch(r"thr(\d+)", spec)              # interval-matched (both endpoints)
    if m:
        return None, float(m.group(1)), "ends"
    m = re.fullmatch(r"tgt(\d+)", spec)              # distance to the TARGET day only
    if m:
        return None, float(m.group(1)), "tgt"
    raise ValueError(f"bad --fit {spec}")


def source_cells(zname):
    """The cells that the model is conditioned on: frame 0 of the test zarr, and their stored cell-type labels."""
    import zarr
    z = zarr.open(f"{MZ.TESTZ_DIR}/{zname}.zarr", mode="r")
    X = np.asarray(z["video"][:, 0, :], dtype=np.float32)
    # The model output and the cache are log1p of counts scaled to 10,000; the source cells are converted to the
    # same unit (the conversion leaves an already converted matrix unchanged).
    X = OC.to_model_space(X, where="baselines:source_cells")
    lab = np.asarray(z["real_cell_type"][:, 0]).astype(str)
    return X, lab


def emit(X, out):
    os.makedirs(os.path.dirname(out), exist_ok=True)
    np.save(out, X.astype(np.float32))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--study", required=True)
    ap.add_argument("--cond_mode", default="unknown")
    ap.add_argument("--fit", default="global", help="global | thr<D> | tgt<D>")
    a = ap.parse_args()

    K, CAP, METRIC = parse_fit(a.fit)
    pop_sl, ct_sl = fit_dt_slopes(a.study)          # global fit; used as it is or as the fallback
    TAG = "dtlin" if a.fit == "global" else f"dtlin{a.fit}"
    os.makedirs(PRED_DIR, exist_ok=True)
    n_copy = n_lin = 0

    # source = the real preceding time point, as the model receives it
    for d0, d1 in MZ.eval_pairs(a.study):
        zname = MZ.build_pair_zarr(a.study, d0, d1, a.cond_mode)
        if zname is None:
            continue
        X, lab = source_cells(zname)
        emit(X, f"{PRED_DIR}/pred_copy_{a.study}_d{d0}_d{d1}_{a.cond_mode}.npy"); n_copy += 1
        dt = _x_of(d1) - _x_of(d0)
        if K is not None or CAP is not None:
            lp, lc = local_slopes(a.study, d0, d1, K, CAP, METRIC)
            pop_use, ct_use = (lp, lc) if lp is not None else (pop_sl, ct_sl)
        else:
            pop_use, ct_use = pop_sl, ct_sl
        # two emissions: per cell type (for metrics within cell types) and pooled (for population metrics)
        emit(X + np.vstack([ct_use.get(c, pop_use) for c in lab]) * dt,
             f"{PRED_DIR}/pred_{TAG}ct_{a.study}_d{d0}_d{d1}_{a.cond_mode}.npy")
        emit(X + pop_use[None, :] * dt,
             f"{PRED_DIR}/pred_{TAG}pop_{a.study}_d{d0}_d{d1}_{a.cond_mode}.npy"); n_lin += 1

    print(f"BASELINES_DONE {a.study} onestep: copy={n_copy} dtlin={n_lin}")
    exp = len(list(MZ.eval_pairs(a.study)))
    assert n_copy == exp and n_lin == exp, f"expected {exp} each, got {n_copy}/{n_lin}"


if __name__ == "__main__":
    main()
