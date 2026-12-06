#!/usr/bin/env python
"""Tasks 3 and 4: last-step (E12.5 -> E13.5) evaluation on a meta-DEG list and on its non-linear subset (step 3 of
methods/2_14_celltype_specificity_scores.md).

Inputs:  <T34>/pseudobulk_real_late.npz (step 1 of methods/2_13_temporal_gene_programs.md); <T34>/seed_t34_e125_exact.npz (step 1 of methods/2_14_celltype_specificity_scores.md);
         every <T34>/pseudobulk_gen_e125_<model>_tde125.npz (step 3 of methods/2_14_celltype_specificity_scores.md); resample_e125_3seed.npz and dataceil_e125_3seed.npz of
         the comparison methods (pipeline/baselines/; rows are absent when a file is absent).
Outputs: <T34>/laststep_onestep_anova.csv, one row per model and per analytic baseline; the rows of the ablation models are
         source_data/embryo/ablation_scores/laststep_onestep_anova.csv, all rows enter the model cache (group g3_T3T4).

The task asks (a) whether the prediction has cell-type specificity and (b) whether it captures non-linear effects. The gene
set is therefore defined by the step that is tested, not by the whole window:

  META-DEG list = UNION over cell types of that cell type's E12.5 -> E13.5 DEGs.
  Every gene is then scored in EVERY cell type, so a gene that moves in one cell type and
  not another tests specificity directly.

Why not per-tier profile correlations: for a gene dynamic in one cell type, 11 of 12 blocks
are flat, so a "specific-tier r" averages 11 noise correlations against 1 signal. Cell-type
specificity is measured instead by (i) top1ct -- is the largest change in the right cell
type -- and (ii) swing_ctcorr -- the across-cell-type correlation of the change vector.

Metrics, computed on the meta-DEG set and again on its NON-LINEAR subset:
  step_dir      fraction of (gene, cell type) with the right SIGN of change   (chance .5)
  step_r        per-cell-type Pearson of the change across genes, averaged
  step_amp      median |generated change| / |real change|                      (1 = correct)
  swing_ctcorr  per-GENE Pearson, across the 12 cell types, of the change vector -- i.e.
                does the model put the change in the RIGHT cell types
  top1ct        fraction of genes whose largest |change| is in the correct cell type

NON-LINEAR subset = genes that are non-monotone over E9.5..E13.5 in the cell type where
they move most (interior extremum with min(rise, fall) >= DELTA in every pseudo-replicate),
i.e. the genes a linear-in-time model cannot produce.

Usage: python laststep_metrics.py --panel onestep --deg_test anova
"""
import argparse, glob, os, re
import numpy as np, pandas as pd

import config as C
from select_genes import bh, anova_p, FRAC_MIN, FDR

REAL = f"{C.OUT}/pseudobulk_real_late.npz"
# TD_OUTDIR: read the generated pseudobulk files (and write the result) in another folder than <T34>.
_GD = os.environ.get("TD_OUTDIR", C.OUT)


def meta_degs(z, i0, i1, min_step, fdr=FDR, test="anova"):
    """Union over cell types of that cell type's DEGs.

    test="anova"    one-way ANOVA over ALL FIVE stages (same test as select_genes.py):
                    better powered (15 obs vs 6) and selects genes with a real temporal
                    TREND, of which the last step is one segment.
    test="twostage" paired-replicate t-test on E12.5 vs E13.5 only: selects genes that
                    move specifically at the step being predicted.
    Both are then intersected with |last-step change| >= min_step and a detection filter,
    so in either case the gene actually moves at the step being scored.
    """
    mean, rep, frac = z["mean"], z["rep"], z["frac"]
    K = mean.shape[0]
    keep = np.zeros(mean.shape[-1], bool)
    per_ct = {}
    for k in range(K):
        if test == "anova":
            q = bh(anova_p(rep[k])[0])                     # across all 5 stages
        else:
            a, b = rep[k, i0], rep[k, i1]                  # (reps, genes)
            sd = np.sqrt((a.var(0, ddof=1) + b.var(0, ddof=1)) / 2) + 1e-8
            tt = np.abs(a.mean(0) - b.mean(0)) / (sd * np.sqrt(2 / a.shape[0]))
            from scipy import stats as _st
            q = bh(2 * (1 - _st.t.cdf(tt, df=2 * (a.shape[0] - 1))))
        ok = (q < fdr) & (np.abs(mean[k, i1] - mean[k, i0]) >= min_step) \
             & (np.maximum(frac[k, i0], frac[k, i1]) >= FRAC_MIN)
        per_ct[k] = np.flatnonzero(ok)
        keep |= ok
    return np.flatnonzero(keep), per_ct


def nonlinear_mask(z, gi, delta):
    """genes non-monotone over the window in their strongest cell type"""
    mean, rep = z["mean"], z["rep"]
    K, T, _ = mean.shape
    out = []
    for g in gi:
        swing = np.abs(mean[:, -1, g] - mean[:, 0, g])
        k = int(np.argmax(np.ptp(mean[:, :, g], axis=1)))   # cell type that moves most
        p = mean[k, :, g]
        interior = p[1:-1]
        hi, lo = int(np.argmax(interior)) + 1, int(np.argmin(interior)) + 1
        peak = min(p[hi] - p[0], p[hi] - p[-1])
        dip = min(p[0] - p[lo], p[-1] - p[lo])
        if max(peak, dip) < delta:
            out.append(False); continue
        # require the same ordering in every pseudo-replicate
        R = rep[k, :, :, g]                                  # (stages, reps)
        if peak >= dip:
            ok = all(min(R[hi, r] - R[0, r], R[hi, r] - R[-1, r]) > 0 for r in range(R.shape[1]))
        else:
            ok = all(min(R[0, r] - R[lo, r], R[-1, r] - R[lo, r]) > 0 for r in range(R.shape[1]))
        out.append(bool(ok))
    return np.array(out)


def score(real, gen, gi, i0, i1, min_step):
    dr = real[:, i1, gi] - real[:, i0, gi]         # (K, G)
    dg = gen[:, i1, gi] - gen[:, i0, gi]
    m = np.abs(dr) >= min_step
    per_ct = [np.corrcoef(dr[k], dg[k])[0, 1] for k in range(dr.shape[0])
              if dr[k].std() > 1e-9 and dg[k].std() > 1e-9]
    # across-cell-type correlation of the change vector, per gene
    ct = [np.corrcoef(dr[:, j], dg[:, j])[0, 1] for j in range(dr.shape[1])
          if dr[:, j].std() > 1e-9 and dg[:, j].std() > 1e-9]
    top1 = float((np.abs(dg).argmax(0) == np.abs(dr).argmax(0)).mean())
    # A do-nothing predictor makes dg identically 0, so EVERY cell type is skipped above and the
    # mean of an empty list is NaN. That is the UNDEFINED case (Pearson of a constant vector), not
    # missing data, and it reports as 0: no linear relationship is detectable, which is the honest
    # score for a floor and keeps it visible in the figure instead of absent. Note `step_dir` on the
    # same all-zero delta is already a computed 0.0 (sign(0) matches nothing) -- this makes the two
    # agree. An empty list with a NON-constant dg stays NaN: that would be a real anomaly.
    dg_flat = float(np.abs(dg).max()) < 1e-9
    step_r = 0.0 if (not per_ct and dg_flat) else (float(np.mean(per_ct)) if per_ct else float("nan"))
    return dict(n_gene=len(gi),
                step_dir=float((np.sign(dg[m]) == np.sign(dr[m])).mean()),
                step_r=step_r,
                step_amp=float(np.median(np.abs(dg[m]) / np.abs(dr[m]))),
                # same undefined case as step_r above: a do-nothing predictor makes dg flat, every
                # gene is skipped, and nanmedian([]) is NaN. Report 0 -- no relationship detectable.
                swing_ctcorr=(0.0 if (not len(ct) and dg_flat) else float(np.nanmedian(ct))),
                top1ct=float(top1))


def analytic_baselines(real, stages, rep=None, cell_types=None, seed_pb=None):
    """Nulls computable from REAL data alone, on the SAME pseudobulk grid as the models --
    so no cell-count mismatch and no attenuation confound (CellFlow/STATE cannot be added
    this way: their predictions exist only on the proportional test set, not the balanced
    12-cell-type seed pool, so scoring them here would compare unequal n).

      copy    : E13.5 := E12.5   (no change) -- the do-nothing floor
      linear  : per (cell type, gene) least-squares line through E9.5..E12.5 extrapolated
                one step. This is THE null for this task: a linear-in-time model cannot
                produce an interior extremum, so the non-linear subset is exactly where a
                real generator must beat it.
      mean    : E13.5 := the mean over ALL training timepoints of that (cell type, gene)
    """
    i135 = len(stages) - 1
    out = {}
    # The E12.5 column is the SEED, not the full population. score() takes dg = gen[:, E13.5] - gen[:, E12.5], so the E12.5
    # column of a prediction is the reference from which its change is measured. Every generated row carries the seed frame
    # there (main() replaces it), because that is the pool of 1,000 cells per type from which the model started. The analytic
    # rows use the same reference.
    base = np.array(real, float).copy()
    if seed_pb is not None:
        base[:, i135 - 1] = seed_pb
    # COPY = the seed cells carried forward unchanged: "THIS cell did not change". dg is 0 by
    # construction, which is the honest floor.
    cp = base.copy(); cp[:, i135] = base[:, i135 - 1]
    out["[base] copy (no change)"] = cp
    x = np.arange(i135)                      # E9.5..E12.5
    lin = base.copy()
    Y = real[:, :i135, :]                    # (K, T-1, G)
    xm = x.mean(); den = ((x - xm) ** 2).sum()
    slope = np.tensordot(x - xm, Y, axes=([0], [1])).transpose(1, 0, 2)[:, 0, :] if False else \
            np.einsum("t,ktg->kg", x - xm, Y) / den
    inter = Y.mean(1) - slope * xm
    lin[:, i135] = inter + slope * i135
    out["[base] linear extrapolation"] = lin
    mn = base.copy(); mn[:, i135] = real[:, :i135].mean(1)
    # `real[:, :i135].mean(1)` is the mean over all training stages of this grid, per (cell type, gene).
    out["[base] mean (train-time bulk)"] = mn

    # RESAMPLE floor: real cells of the SAME cell type at the last training stage (E12.5), drawn with replacement,
    # n = 1,000 per cell type, three independent repeats (written by build_resample_t34.py of pipeline/baselines/).
    # This row is also 1-NN (cell retrieval) on this panel: the nearest training condition to E13.5 is E12.5, so the
    # retrieval of real cells of type c from the nearest training stage and the resampling of type c from E12.5 are one
    # construction. It is computed once.
    _rs = C.baseline_table("resample_e125_3seed.npz")
    if _rs:
        _z = np.load(_rs, allow_pickle=True)
        _rct = list(_z["cell_types"].astype(str))
        _order = [_rct.index(c) for c in cell_types]
        for _s in range(int(_z["seeds"])):
            rs = np.array(real, float).copy()
            rs[:, i135] = _z["mean"][_order, _s, :]
            out[f"[base] resample / 1-NN sc (same CT, E12.5, n={int(_z['n_draw'])}) s{_s}"] = rs
    else:
        print("  WARNING: resample_e125_3seed.npz missing -- Resample row absent (pipeline/baselines/).")

    # DATA CEILING: independent draws of REAL E13.5 cells of the same type, i.e. the score that a perfect model would get at
    # this number of cells (written by build_resample_t34.py --which dataceil of pipeline/baselines/).
    _dc = C.baseline_table("dataceil_e125_3seed.npz")
    if _dc:
        _z = np.load(_dc, allow_pickle=True)
        _dct = list(_z["cell_types"].astype(str))
        _order = [_dct.index(c) for c in cell_types]
        for _s in range(int(_z["seeds"])):
            dc = np.array(real, float).copy()
            dc[:, i135] = _z["mean"][_order, _s, :]
            out[f"[base] data ceiling (real E13.5, n={int(_z['n_draw'])}) s{_s}"] = dc

    # 1-NN (bulk) = the pseudobulk of the nearest training CONDITION, which among E9.5..E12.5 is (E12.5, same cell type):
    # the mean over ALL real E12.5 cells of that type. This is not the copy row: Copy carries the 1,000 seed cells forward,
    # 1-NN (bulk) substitutes the full-population mean, and the two differ by the sampling noise of a 1,000-cell draw.
    nn = base.copy(); nn[:, i135] = real[:, i135 - 1]
    out["[base] 1-NN (bulk, nearest condition = all E12.5 cells of the type)"] = nn
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--panel", default="onestep", choices=["onestep", "rollout"],
                    help="onestep = tde125 (real E12.5 source); rollout = td95 (both ends generated)")
    ap.add_argument("--delta", type=float, default=0.30)
    ap.add_argument("--min_step", type=float, default=0.20)
    ap.add_argument("--deg_test", default="anova", choices=["anova", "twostage"])
    args = ap.parse_args()

    z = np.load(REAL, allow_pickle=True)
    real, stages = z["mean"], list(z["stages"].astype(str))
    i0, i1 = stages.index("E12.5"), stages.index("E13.5")
    gi, _ = meta_degs(z, i0, i1, args.min_step, test=args.deg_test)
    nl = nonlinear_mask(z, gi, args.delta)
    print(f"meta-DEG list [{args.deg_test}]: {len(gi)} genes; "
          f"non-linear subset {int(nl.sum())}")

    tag = "tde125" if args.panel == "onestep" else "td95"
    win = "e125" if args.panel == "onestep" else "late"
    rows = []
    # The seed pseudobulk: the E12.5 reference from which EVERY row, analytic and generated, is differenced.
    # One file, written by inference/t34_make_seed.py (step 1 of methods/2_14_celltype_specificity_scores.md).
    _cts = list(z["cell_types"].astype(str))
    _seed_pb = None
    _sf = C.SEED_E125
    if os.path.exists(_sf):
        _sz = np.load(_sf, allow_pickle=True)
        _sct = _sz["seed_cell_type"].astype(str)
        _sx = _sz["seed_expr"]
        _seed_pb = np.stack([_sx[_sct == c.lower()].mean(0) for c in _cts])
        print(f"seed reference: {_sf} ({len(_sx)} cells, "
              f"{[int((_sct == c.lower()).sum()) for c in _cts]} per type)")
    else:
        print(f"WARNING: {_sf} missing -- analytic rows fall back to the FULL-population E12.5 "
              f"reference, which is not what the models are differenced from")

    for nm, pred in analytic_baselines(real, stages, z.get("rep"), _cts, _seed_pb).items():
        a = score(real, pred, gi, i0, i1, args.min_step)
        b = score(real, pred, gi[nl], i0, i1, args.min_step)
        rows.append(dict(model=nm, **{f"all_{k}": v for k, v in a.items()},
                         **{f"nl_{k}": v for k, v in b.items()}))
    for f in sorted(glob.glob(f"{_GD}/pseudobulk_gen_{win}_*_{tag}.npz")):
        base = re.sub(rf"^pseudobulk_gen_{win}_|_{tag}\.npz$", "", os.path.basename(f))
        y = np.load(f, allow_pickle=True)
        gs, gc = list(y["stages"].astype(str)), list(y["cell_types"].astype(str))
        full = np.array(real, float).copy()
        # Replace EVERY stage present in the generated file, including its SEED frame. The seed frame is the balanced pool
        # of 1,000 cells per type from which the model started; the real array holds the full population of that cell type
        # (1,800 to 27,000 cells). With the seed frame as reference, a copy of the seed scores a change of exactly 0.
        for st in gs:
            ti = stages.index(st)
            for k, c in enumerate(z["cell_types"].astype(str)):
                full[k, ti] = y["mean"][gc.index(c), gs.index(st)]
        r_all = score(real, full, gi, i0, i1, args.min_step)
        r_nl = score(real, full, gi[nl], i0, i1, args.min_step)
        rows.append(dict(model=base, **{f"all_{k}": v for k, v in r_all.items()},
                         **{f"nl_{k}": v for k, v in r_nl.items()}))
    t = pd.DataFrame(rows)
    t.to_csv(f"{_GD}/laststep_{args.panel}_{args.deg_test}.csv", index=False)
    pd.set_option("display.width", 250)
    show = ["model", "all_step_dir", "all_step_r", "all_step_amp", "all_swing_ctcorr",
            "all_top1ct", "nl_step_dir", "nl_step_r", "nl_step_amp", "nl_swing_ctcorr"]
    print(t[show].round(3).to_string(index=False))
    print(f"\nwrote {_GD}/laststep_{args.panel}_{args.deg_test}.csv")


if __name__ == "__main__":
    main()
