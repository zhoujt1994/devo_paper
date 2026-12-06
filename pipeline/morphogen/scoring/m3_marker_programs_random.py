#!/usr/bin/env python
"""Step 3 of methods/4a_05_morphogen_marker_programs.md: the marker-program scoring of step 1 of methods/4a_05_morphogen_marker_programs.md with the Devo runs random_s42,
random_s7 and random_s13 added (Figure 4C and Figure S10E).

Differences from scoring/m3_marker_programs.py (inputs and outputs only): the model list adds ("Devo random", s) =
<work>/morphogen/ot_pairing/morph/devo/results_random_s<s>/step010000 (step 3 of methods/4a_02_morphogen_heldout_combinations.md); the method list and the bootstrap of the
differences add these runs; the output folder is <work>/morphogen/m3_rescore. scoring/validate_m3.py checks that the columns
of the other methods equal those of step 1 of methods/4a_05_morphogen_marker_programs.md.

Inputs:  as scoring/m3_marker_programs.py, and the predictions of step 3 of methods/4a_02_morphogen_heldout_combinations.md.
Outputs: <work>/morphogen/m3_rescore/m3_*.csv; stored in the repository: m3_per_well_scores.csv, m3_program_correlations.csv
         (source_data/morphogen/m3_rescore/).

M3: regional / pathway marker programs, measured vs predicted, on the 162 held-out wells.

SCORE DEFINITION. Per gene g, mu_g and sd_g are computed over ALL real cells of the test set
(the `true` adata, 63,838 cells, plates p1,p3,p4,p5; log1p CP10K on the 1980 panel). A cell's
program score is mean_g (x_g - mu_g) / sd_g over the program genes. A well's score is the mean
over its cells, which equals mean_g (pseudobulk_g - mu_g)/sd_g, so it is linear in the well
pseudobulk. That lets the pseudobulk-level baselines (additive, Linear) be put on the same
scale: their predicted change in score is mean_g (predicted response_g / sd_g).

WELLS = (cocktail, plate), the 162 wells in design/panelB_model_arms.csv, built exactly as
lib/score_model_arms_v3.py groups them (condition x real_cell_type of the true adata).

  measured change   = mean(true cells of the well) - mean(paired ctrl cells of the well)
  model change      = mean(generated cells)        - mean(the same paired ctrl cells)
  additive / Linear = the original build_nulls() vectors (score_model_arms_v3.py), which are
                      responses relative to the full same-plate CONTROL pseudobulk of the
                      processed h5ad. Imported, not reimplemented.
  train-mean        = mean training response on the plate (one vector per plate): a null
                      that can only capture plate/background differences.
  ceiling           = split-half: measured change on half A vs half B of the well's cells
                      (one random permutation, seed 0, as in the scorer).

REAL-DATA SANITY CHECK uses every (cocktail, plate) well with >= 40 cells on the kept plates
(training + held-out + the one unscored), score change vs same-plate CONTROL from the
processed h5ad, regressed on factor presence with plate fixed effects.
"""
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1] / "lib"))
import mpaths as MP  # noqa: E402  (locations; also puts <repo>/code on sys.path)
import os
import sys

sys.dont_write_bytecode = True        # never write __pycache__ into the original folder
import numpy as np
import pandas as pd
import anndata as ad
from scipy.stats import pearsonr, spearmanr

F4 = MP.F4
R2 = MP.R2
OUT = MP.M3R
M3DIR = MP.M3
RAND = (MP.OTM + "/devo")
PANEL = (MP.DS + "/morphogen_panel1980.csv")
sys.path.insert(0, MP.LIB)
import score_model_arms_v3 as SC      # noqa: E402  (imports panel_a / panel_b modules)
A, B = SC.A, SC.B

PROGRAMS = {
    "anterior": ["FOXG1", "SIX3", "OTX2", "EMX2", "LHX2"],
    "posterior": ["HOXA2", "HOXB2", "HOXB4", "HOXB5", "GBX2"],
    "ventral": ["NKX2-2", "FOXA2", "NKX6-1", "OLIG2"],
    "dorsal": ["PAX3", "PAX7", "MSX1", "MSX2", "WNT1"],
    "mDA": ["TH", "LMX1A", "LMX1B", "EN1", "EN2", "NR4A2", "FOXA2", "DDC", "SLC6A3"],
    "RA_targets": ["CYP26A1", "CRABP1", "CRABP2", "RARB", "HOXA1"],
}
MODEL_DIRS = {}
for s, suf in ((42, ""), (7, "_s7"), (13, "_s13")):
    MODEL_DIRS[("Devo scratch", s)] = f"{R2}/results_hoct_morph1980_v3_scratch{suf}/step010000"
    MODEL_DIRS[("STATE", s)] = f"{R2}/results_state_morph1980_v3{suf}/step000000"
    MODEL_DIRS[("CellFlow", s)] = f"{R2}/results_cellflow_morph1980_v3{suf}/step000000"
    MODEL_DIRS[("Devo random", s)] = f"{RAND}/results_random_s{s}/step010000"
N_BOOT, MIN_CELLS = 2000, 40
rng_boot = np.random.default_rng(1)

genes = pd.read_csv(PANEL).gene.astype(str).to_numpy()
gi = {g: i for i, g in enumerate(genes)}
for p, gs in PROGRAMS.items():
    miss = [g for g in gs if g not in gi]
    assert not miss, (p, miss)


def dense(a):
    return np.asarray(a.X.todense() if hasattr(a.X, "todense") else a.X, dtype=np.float32)


# ---------------- real test cells: mu, sd, detection ----------------
ref = MODEL_DIRS[("Devo scratch", 42)]
t = ad.read_h5ad(f"{ref}/morphogen_test_true_adata.h5ad")
c = ad.read_h5ad(f"{ref}/morphogen_test_ctrl_adata.h5ad")
Xt, Xc = dense(t), dense(c)
cond = t.obs["condition"].astype(str).to_numpy()
plate = t.obs["real_cell_type"].astype(str).to_numpy()
assert (plate == c.obs["real_cell_type"].astype(str).to_numpy()).all()
# scale check: log1p CP10K on the panel -> expm1 row sums 1e4
rs = np.expm1(Xt[:2000].astype(np.float64)).sum(1)
print(f"true adata expm1 row sum: median {np.median(rs):.1f} (expect 1e4)")
mu = Xt.mean(0)
sd = Xt.std(0)
det_test = (Xt > 0).mean(0)

wells = pd.read_csv(f"{F4}/panelB_model_arms.csv")
wells = wells[(wells.model_arm == "scratch") & (wells.step == 10000)
              & (wells.arm == "additive")][["cocktail", "plate", "background", "n_cells"]]
wells = wells.reset_index(drop=True)
assert len(wells) == 162

rows_of = pd.Series(range(len(cond))).groupby([cond, plate]).apply(np.asarray).to_dict()
for (cc, pp, n) in wells[["cocktail", "plate", "n_cells"]].itertuples(index=False):
    assert len(rows_of[(cc, pp)]) == n

# ---------------- the full processed h5ad (nulls + sanity check) ----------------
additive, train_mu, k_sat, linear = SC.build_nulls()
Xf, ck_f, pl_f = B.load_cells()
det_full = np.asarray((Xf > 0).mean(0)).ravel()

gene_rows = []
for p, gs in PROGRAMS.items():
    for g in gs:
        gene_rows.append(dict(program=p, gene=g, det_frac_test_true=det_test[gi[g]],
                              det_frac_all_kept_plates=det_full[gi[g]],
                              mean_log1p=mu[gi[g]], sd_cells=sd[gi[g]]))
pd.DataFrame(gene_rows).to_csv(f"{OUT}/m3_gene_detection.csv", index=False)
print(pd.DataFrame(gene_rows).round(4).to_string())


def prog_w(p):
    idx = np.array([gi[g] for g in PROGRAMS[p] if sd[gi[g]] > 0])
    return idx, 1.0 / sd[idx]


def score_delta(vec, p):
    """Change in program score for a pseudobulk RESPONSE vector (mean_g delta_g / sd_g)."""
    idx, w = prog_w(p)
    return float(np.mean(vec[idx] * w))


def score_abs(vec, p):
    idx, w = prog_w(p)
    return float(np.mean((vec[idx] - mu[idx]) * w))


# ---------------- per-well table ----------------
gens = {}
for k, dpath in MODEL_DIRS.items():
    g = ad.read_h5ad(f"{dpath}/morphogen_test_generated_adata.h5ad")
    t2 = ad.read_h5ad(f"{dpath}/morphogen_test_true_adata.h5ad", backed="r")
    assert (t2.obs["condition"].astype(str).to_numpy() == cond).all(), k
    assert (t2.obs["real_cell_type"].astype(str).to_numpy() == plate).all(), k
    # true cells identical to the reference arm (spot check 500 rows)
    sel = np.sort(np.random.default_rng(0).choice(len(cond), 500, replace=False))
    assert np.allclose(np.asarray(t2.X[sel]), Xt[sel]), f"{k}: true cells differ"
    gens[k] = dense(g)
    rs = np.expm1(gens[k][:2000].astype(np.float64)).sum(1)
    print(f"{k}: generated expm1 row sum median {np.median(rs):.1f}")
    del g, t2

rng_half = np.random.default_rng(0)
recs = []
for w in wells.itertuples(index=False):
    idx = rows_of[(w.cocktail, w.plate)]
    iA, iB = np.array_split(rng_half.permutation(idx), 2)
    ctrl_m = Xc[idx].mean(0)
    meas = Xt[idx].mean(0) - ctrl_m
    hA = Xt[iA].mean(0) - Xc[iA].mean(0)
    hB = Xt[iB].mean(0) - Xc[iB].mean(0)
    add = additive(w.cocktail, w.plate)
    lin = linear("Linear", w.cocktail, w.plate)
    for p in PROGRAMS:
        r = dict(cocktail=w.cocktail, plate=w.plate, background=w.background, program=p,
                 control_score=score_abs(ctrl_m, p),
                 measured_score=score_abs(Xt[idx].mean(0), p),
                 measured_delta=score_delta(meas, p),
                 halfA_delta=score_delta(hA, p), halfB_delta=score_delta(hB, p),
                 additive_delta=score_delta(add, p), Linear_delta=score_delta(lin, p),
                 train_mean_delta=score_delta(train_mu[w.plate], p))
        for (m, s), X in gens.items():
            r[f"{m} s{s}_delta"] = score_delta(X[idx].mean(0) - ctrl_m, p)
        recs.append(r)
pw = pd.DataFrame(recs)
pw.to_csv(f"{OUT}/m3_per_well_scores.csv", index=False)

METHODS = ([f"{m} s{s}" for m in ("Devo scratch", "STATE", "CellFlow", "Devo random") for s in (42, 7, 13)]
           + ["additive", "Linear", "train_mean"])


def corr_ci(x, y):
    x, y = np.asarray(x), np.asarray(y)
    n = len(x)
    pr, sr = pearsonr(x, y)[0], spearmanr(x, y)[0]
    b = rng_boot.integers(0, n, size=(N_BOOT, n))
    bp = np.array([np.corrcoef(x[i], y[i])[0, 1] for i in b])
    bs = np.array([spearmanr(x[i], y[i])[0] for i in b])
    return pr, *np.nanpercentile(bp, [2.5, 97.5]), sr, *np.nanpercentile(bs, [2.5, 97.5])


def diff_ci(x1, x2, y):
    """bootstrap CI of pearson(x1,y) - pearson(x2,y), same resampled wells"""
    x1, x2, y = map(np.asarray, (x1, x2, y))
    n = len(y)
    b = rng_boot.integers(0, n, size=(N_BOOT, n))
    d = np.array([np.corrcoef(x1[i], y[i])[0, 1] - np.corrcoef(x2[i], y[i])[0, 1] for i in b])
    obs = np.corrcoef(x1, y)[0, 1] - np.corrcoef(x2, y)[0, 1]
    return obs, *np.nanpercentile(d, [2.5, 97.5]), float(np.mean(d <= 0))


out, dout = [], []
for p in PROGRAMS:
    for bg in ("all", "NGN2", "ASCL1"):
        k = pw[pw.program == p] if bg == "all" else pw[(pw.program == p) & (pw.background == bg)]
        y = k.measured_delta.to_numpy()
        ceil = corr_ci(k.halfA_delta, k.halfB_delta)
        out.append(dict(program=p, background=bg, method="split-half ceiling", n_wells=len(k),
                        sd_measured_delta=y.std(), **dict(zip(
                            ["pearson", "p_lo", "p_hi", "spearman", "s_lo", "s_hi"], ceil))))
        for m in METHODS:
            x = k[f"{m}_delta"].to_numpy()
            out.append(dict(program=p, background=bg, method=m, n_wells=len(k),
                            sd_measured_delta=y.std(), sd_pred_delta=x.std(),
                            slope_pred_on_meas=np.polyfit(y, x, 1)[0],
                            **dict(zip(["pearson", "p_lo", "p_hi", "spearman", "s_lo", "s_hi"],
                                       corr_ci(x, y)))))
        for s in (42, 7, 13):
            for other in (f"STATE s{s}", "additive", "Linear", f"CellFlow s{s}"):
                for dvm in ("Devo scratch", "Devo random"):
                    o, lo, hi, pneg = diff_ci(k[f"{dvm} s{s}_delta"], k[f"{other}_delta"], y)
                    dout.append(dict(program=p, background=bg, A=f"{dvm} s{s}", B=other,
                                     pearson_diff=o, lo=lo, hi=hi, boot_frac_le0=pneg))
res = pd.DataFrame(out)
res.to_csv(f"{OUT}/m3_program_correlations.csv", index=False)
pd.DataFrame(dout).to_csv(f"{OUT}/m3_program_corr_differences.csv", index=False)
pd.set_option("display.width", 250)
print(res[res.background == "all"].round(3).to_string())

# ---------------- mDA ranking over cocktails ----------------
k = pw[pw.program == "mDA"]
pc = k.groupby("cocktail")[["measured_delta"] + [f"{m}_delta" for m in METHODS]].mean()
top5 = set(pc.measured_delta.nlargest(5).index)
rk = []
for m in METHODS:
    x = pc[f"{m}_delta"]
    rk.append(dict(method=m, n_cocktails=len(pc), spearman=spearmanr(x, pc.measured_delta)[0],
                   top5_measured_in_top10_pred=len(top5 & set(x.nlargest(10).index)),
                   top5_measured_in_top5_pred=len(top5 & set(x.nlargest(5).index))))
# split-half ceiling for the ranking
kh = k.groupby("cocktail")[["halfA_delta", "halfB_delta"]].mean()
rk.append(dict(method="split-half ceiling (A vs B)", n_cocktails=len(kh),
               spearman=spearmanr(kh.halfA_delta, kh.halfB_delta)[0],
               top5_measured_in_top10_pred=len(set(kh.halfA_delta.nlargest(5).index)
                                               & set(kh.halfB_delta.nlargest(10).index)),
               top5_measured_in_top5_pred=len(set(kh.halfA_delta.nlargest(5).index)
                                              & set(kh.halfB_delta.nlargest(5).index))))
rk = pd.DataFrame(rk)
rk.to_csv(f"{OUT}/m3_mDA_cocktail_ranking.csv", index=False)
pc.sort_values("measured_delta", ascending=False).to_csv(f"{OUT}/m3_mDA_per_cocktail.csv")
print(rk.round(3).to_string())
print("top-5 measured mDA cocktails:\n", pc.measured_delta.nlargest(5).round(3).to_string())

# ---------------- real-data sanity check over all wells ----------------
rows_f = pd.Series(range(len(ck_f))).groupby([ck_f, pl_f]).apply(np.asarray).to_dict()
cks = sorted(set(ck_f))
doses = pd.DataFrame([A.parse(x) for x in cks], index=cks)
train = set(open(f"{M3DIR}/train_cocktails_from_train_zarr.txt").read().split("\n"))
ctrl_pb = {p: B.mean_rows(Xf, rows_f[(A.CONTROL, p)]) for p in B.KEEP}
srec = []
for (cc, pp), ii in rows_f.items():
    if cc == A.CONTROL or len(ii) < MIN_CELLS:
        continue
    resp = B.mean_rows(Xf, ii) - ctrl_pb[pp]
    r = dict(cocktail=cc, plate=pp, background=B.BG_OF[pp], n_cells=len(ii),
             split="train" if cc in train else "heldout",
             **{f: doses.loc[cc, f] for f in A.FACTORS})
    for p in PROGRAMS:
        r[p] = score_delta(resp, p)
    srec.append(r)
sw = pd.DataFrame(srec)
sw.to_csv(f"{OUT}/m3_realdata_all_wells.csv", index=False)
print(f"real-data wells: {len(sw)} ({(sw.split == 'train').sum()} train)")

srows = []
for p in PROGRAMS:
    for bg in ("all", "NGN2", "ASCL1"):
        k = sw if bg == "all" else sw[sw.background == bg]
        Xd = np.column_stack([(k[f] > 0).astype(float) for f in A.FACTORS]
                             + [(k.plate == q).astype(float) for q in sorted(set(k.plate))])
        y = k[p].to_numpy()
        coef, res_, *_ = np.linalg.lstsq(Xd, y, rcond=None)
        resid = y - Xd @ coef
        dof = len(y) - Xd.shape[1]
        cov = np.linalg.pinv(Xd.T @ Xd) * (resid @ resid / dof)
        for j, f in enumerate(A.FACTORS):
            on = k[f] > 0
            # single-factor dose response on this program (only that factor non-zero)
            only = (k[A.FACTORS].gt(0).sum(1) == 1) & on
            rho = (spearmanr(k.loc[only, f], k.loc[only, p])[0] if only.sum() >= 4
                   else np.nan)
            srows.append(dict(program=p, background=bg, factor=f, n_wells=len(k),
                              n_with_factor=int(on.sum()), coef_presence=coef[j],
                              t=coef[j] / np.sqrt(cov[j, j]),
                              mean_with=k.loc[on, p].mean(), mean_without=k.loc[~on, p].mean(),
                              single_factor_n=int(only.sum()),
                              single_factor_dose_spearman=rho))
san = pd.DataFrame(srows)
san.to_csv(f"{OUT}/m3_realdata_factor_association.csv", index=False)
print(san[san.background == "all"].round(3).to_string())
print("done")
