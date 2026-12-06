#!/usr/bin/env python
"""Glioblastoma organoids: agreement of the predicted with the real change in expression (step 8 of methods/3_05_glioblastoma_organoids.md; Figure 3C).

Jacob et al. 2019, the three patients with week 2 and week 24. The organoid model has not seen these cells.
Change = population mean at week 24 minus week 2 of the cells of one patient, log expression (1,925 panel genes).
  devo     the real week-2 cells of the patient moved to day 168 by Devo (mean of 3 training seeds), minus the source cells
  linear   the linear trend of healthy organoids applied to the same week-2 cells, three variants of the fit:
           dtlinpop (all training days), dtlinthr15pop (transitions near both endpoints), dtlintgt15pop (near the target day)
Gene sets (chosen from the real data only):
  own patient, rank-sum top 50     rank-sum test over single cells, week 24 against week 2; 50 genes with the largest |statistic|
  own patient, rank-sum q<0.05     every gene with Benjamini-Hochberg q < 0.05 in that test
  consistent, DESeq2               DESeq2 ~patient + time over the three patients, adjusted P < 0.05, panel genes
  all panel genes
Second table: genes whose significant real change has the sign opposite to the healthy linear trend (the strongest linear
variant on the per-patient top-50 genes); fraction with the correct sign under Devo, binomial test against 0.5.

Inputs   real cells of the disease atlas (modules/disease_common.py load_atlas)
         organoid cache of gbm_<patient> at days 14 and 168 (modules/organoid_cache.py, basis `all`)
         $DEVO_PAPER_WORK/organoid_disease/gbm/preds/pred_d1_ast_gbm_<patient>_s<seed>_1s_gbm_<patient>_d14_d168_unknown.npy (step 6 of methods/3_05_glioblastoma_organoids.md)
         .../pred_copy_*, pred_dtlinpop_*, pred_dtlinthr15pop_*, pred_dtlintgt15pop_* (step 7 of methods/3_05_glioblastoma_organoids.md)
         $DEVO_PAPER_WORK/organoid_disease/disease/deseq_results/Glioblastoma_time__ALL.csv (step 3 of methods/3_05_glioblastoma_organoids.md)
Outputs  <out>/gbm_scores.csv, <out>/gbm_specific.csv, <out>/gbm_specific_genes.csv
         <out> = $DEVO_PAPER_WORK/organoid_disease/gbm/tables, or the first argument.
         gbm_scores.csv and gbm_specific.csv are the tables source_data/organoid_disease/gbm_scores.csv and gbm_specific.csv.

    python pipeline/organoid_disease/scoring/gbm_scores.py [out_dir]
"""
import glob
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "code"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "modules"))
from common.paths import WORK

import disease_common as C
import organoid_cache as OCache
from scipy.stats import ranksums, binomtest
from statsmodels.stats.multitest import multipletests

P = str(WORK / "organoid_disease" / "gbm" / "preds"); B = str(WORK / "organoid_disease" / "disease")
O = sys.argv[1] if len(sys.argv) > 1 else str(WORK / "organoid_disease" / "gbm" / "tables"); os.makedirs(O, exist_ok=True)
D1TAG = "d1_ast"
PAT = ["8165C", "8165PV", "8167"]; genes = np.load(C.GENES, allow_pickle=True).astype(str)
LIN = {"dtlinpop": "linear, all training days", "dtlinthr15pop": "linear, nearby days", "dtlintgt15pop": "linear, days near the target"}
a = C.load_atlas(); obs = a.obs; samp = obs["sample"].astype(str).values
res = pd.read_csv(f"{B}/deseq_results/Glioblastoma_time__ALL.csv", index_col=0); cons = [g for g in res.index[res.padj < 0.05] if g in set(genes)]
r_ = lambda x, y: float(np.corrcoef(x, y)[0, 1]); cos = lambda x, y: float(x @ y / np.linalg.norm(x) / np.linalg.norm(y)); D, rows = {}, []
for p in PAT:
    X0, X1 = np.asarray(a.X[np.where(samp == f"{p}_2wk")[0]], np.float64), np.asarray(a.X[np.where(samp == f"{p}_24wk")[0]], np.float64)
    st = np.nan_to_num(ranksums(X1, X0, axis=0).statistic); pv = ranksums(X1, X0, axis=0).pvalue; q = multipletests(np.nan_to_num(pv, nan=1.0), method="fdr_bh")[1]
    pat = f"gbm_{p}"; b = f"{pat}_d14_d168"; src = np.load(f"{P}/pred_copy_{b}_unknown.npy").astype(np.float64).mean(0)
    c0, c1 = OCache.load(pat, 14, "all")["pop"].astype(np.float64), OCache.load(pat, 168, "all")["pop"].astype(np.float64)
    assert np.allclose(c0, X0.mean(0), atol=0.02) and np.allclose(c1, X1.mean(0), atol=0.02), "cache and atlas cells disagree"
    fs = sorted(glob.glob(f"{P}/pred_{D1TAG}_{pat}_s*_1s_{b}_unknown.npy")); assert len(fs) == 3
    d = pd.DataFrame({"real": c1 - c0, "devo": np.mean([np.load(f).astype(np.float64).mean(0) - src for f in fs], 0), "wk2": c0, "wk24": c1, "stat": st, "q": q}, index=genes)
    for k in LIN:
        d[k] = np.load(f"{P}/pred_{k}_{b}_unknown.npy").astype(np.float64).mean(0) - src
    D[p] = d; sets = {"own patient, rank-sum top 50": d.stat.abs().nlargest(50).index, "own patient, rank-sum q<0.05": d.index[d.q < 0.05], "consistent, DESeq2": cons, "all panel genes": d.index}
    for name, idx in sets.items():
        x = d.loc[idx]; rec = dict(patient=p, genes=name, n=len(idx), devo_r=r_(x.devo, x.real), devo_cos=cos(x.devo.values, x.real.values), devo_sign=float((np.sign(x.devo) == np.sign(x.real)).mean()))
        for k in LIN:
            rec[f"{k}_r"] = r_(x[k], x.real); rec[f"{k}_cos"] = cos(x[k].values, x.real.values); rec[f"{k}_sign"] = float((np.sign(x[k]) == np.sign(x.real)).mean())
        rows.append(rec)
R = pd.DataFrame(rows); R.to_csv(f"{O}/gbm_scores.csv", index=False); pd.set_option("display.width", 260); print(R.round(2).to_string(index=False))
best = max(LIN, key=lambda k: R[R.genes == "own patient, rank-sum top 50"][f"{k}_r"].mean()); print("strongest linear baseline on the per-patient genes:", best, LIN[best])


# ---- Genes whose significant change in the tumour cells has the sign OPPOSITE to the healthy trend. Genes: own patient,
# rank-sum q < 0.05 and |real change| >= 0.15; and the consistent DESeq2 genes.
def partial(x, y, c):
    A_ = np.c_[c, np.ones(len(c))]; return r_(x - A_ @ np.linalg.lstsq(A_, x, rcond=None)[0], y - A_ @ np.linalg.lstsq(A_, y, rcond=None)[0])


sp_rows, sp_genes = [], []
for p in PAT:
    d = D[p]
    for name, idx in (("own patient, q<0.05 and |change|>=0.15", d.index[(d.q < 0.05) & (d.real.abs() >= 0.15)]), ("consistent, DESeq2", cons)):
        x = d.loc[idx]; spec = np.sign(x[best]) != np.sign(x.real); ok = np.sign(x.devo) == np.sign(x.real)
        sp_rows.append(dict(patient=p, genes=name, n=len(x), n_specific=int(spec.sum()), devo_right_specific=float(ok[spec].mean()), p_binom=binomtest(int(ok[spec].sum()), int(spec.sum()), 0.5).pvalue,
                            n_shared=int((~spec).sum()), devo_right_shared=float(ok[~spec].mean()), devo_r_specific=r_(x.devo[spec], x.real[spec]), linear_r_specific=r_(x[best][spec], x.real[spec]),
                            devo_partial=partial(x.devo.values, x.real.values, x[best].values)))
        if name.startswith("own"):
            sp_genes += [dict(patient=p, gene=g, real=x.real[g], devo=x.devo[g], healthy=x[best][g], devo_right=bool(ok[g])) for g in x.index[spec]]
SP = pd.DataFrame(sp_rows); SP.to_csv(f"{O}/gbm_specific.csv", index=False); print(SP.round(2).to_string(index=False))
pd.DataFrame(sp_genes).to_csv(f"{O}/gbm_specific_genes.csv", index=False)
print("GBM_SCORES_DONE", O)
