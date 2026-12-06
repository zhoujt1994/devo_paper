#!/usr/bin/env python
"""Shift of mutant animals along the wild-type time axis, real and predicted, per animal (step 4 of methods/3_07_asd_developmental_delay.md; writes the table of Figure 3E).

Predictions: gen_clockpred.py (preds_cp/): every animal's cells of stage s moved to t (E14.5 -> P4, P4 -> P14, E14.5 -> P14).
For a level (all cells, or one class: generated cells are grouped by the class of their SOURCE cell):
  axis d        the wild-type change over the interval that ENDS at t: real wild type at t - real wild type at the previous
                sampled stage (mean over wild-type animals), on the 300 panel genes with the largest |DESeq2 statistic| for
                wild type over that interval (deseq_time/)
  position      of a vector v:  v . d / d.d       (fractions of that interval; a difference of positions is a shift)
  REAL shift    of genotype g at t = mean position of its real animals at t - mean position of the real wild-type animals at t
  MODEL shift   mean position of the animals PREDICTED from mutant animals of s - mean position of the animals predicted
                from wild-type animals of s. Both sides are predictions, so an error of the model's time step cancels.
  LINEAR        "the mutant develops as wild type": animal at s + (WT_t - WT_s); its shift is the real shift at s on the same axis
  NO SHIFT      0
Tests: Wilcoxon rank-sum (Mann-Whitney), animals as replicates: per genotype against wild type, and all mutant animals
pooled against wild type. `p_beyond_input`: rank-sum on the residual of the predicted position after a linear fit on the
animal's real position at s.
Per (model, level, move): mean shift, genotypes younger, r over the 11 genotypes with the real shift, mean absolute error.
GENES: contribution of gene j to a shift = (difference)_j * d_j / d.d ; the contributions of the 300 genes sum to the shift.
Models: every file of preds_cp/ is read; the model name is taken from the file name (`..._schw2_<model>_s<seed>_...`) and the
position is the mean over the 3 training seeds (asserted). The paper uses the model `wt` and the rows `real` and `linear`.

Inputs   SP.H/build/cells.npz; SP.H/preds_cp/*.npz; SP.H/deseq_time/<s>__<t>__WT.csv; configs/panel_human_mouse.tsv
Outputs  (folder = first argument, default SP.H) clockpred_genotype_deseqall.csv (the table
         source_data/organoid_disease/clockpred_genotype_deseqall.csv), clockpred_summary_deseqall.csv,
         clockpred_animals_deseqall.csv, clockpred_genes_deseqall.csv
Resources: 1 CPU, a few minutes, less than 4 GB.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "code"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "modules"))
import schwarz_paths as SP
import glob, os
import numpy as np, pandas as pd
from scipy.stats import mannwhitneyu, pearsonr
H = str(SP.H); OUT = sys.argv[1] if len(sys.argv) > 1 else H; NG, MINC = 300, 30
MOVES = [("cx_e14", "cx_p4"), ("cx_e14", "cx_p14"), ("cx_p4", "cx_p14")]; PREV = {"cx_p4": "cx_e14", "cx_p14": "cx_p4"}
LEVELS = ["ALL", "Excitatory Neurons", "Inhibitory Neurons"]
z = dict(np.load(f"{H}/build/cells.npz", allow_pickle=False))      # dict(): decompress every array once
pm = pd.read_csv(SP.PANEL_MAP, sep="\t", header=None, names=["human", "mouse"])
geno = pd.Series(z["genotype"], index=z["sample"]).groupby(level=0).first(); genos = sorted(set(geno) - {"WT"})
mwu = lambda a, b: float(mannwhitneyu(a, b, alternative="two-sided").pvalue) if len(a) >= 2 and len(b) >= 2 else np.nan


def animal_means(tag, level):
    m = (z["tag"] == tag) & ((z["cls"] == level) | (level == "ALL")); out = {}
    for s in np.unique(z["sample"][m]):
        i = np.where(m & (z["sample"] == s))[0]
        if len(i) >= MINC:
            out[s] = z["X"][i].astype(np.float64).mean(0)
    return out


def gmean(V, mut):
    """mean over genotypes of the genotype mean (mut) or mean over wild-type animals."""
    if not mut:
        return np.mean([v for a, v in V.items() if geno[a] == "WT"], 0)
    return np.mean([np.mean([v for a, v in V.items() if geno[a] == g], 0) for g in genos if any(geno[a] == g for a in V)], 0)


REAL = {(t, L): animal_means(t, L) for t in ("cx_e14", "cx_p4", "cx_p14") for L in LEVELS}
PRED = {}
for f in sorted(glob.glob(f"{H}/preds_cp/*.npz")):
    arm = os.path.basename(f).split("schw2_")[1].split("_s")[0]; q = np.load(f)
    for k, s, t, smp, c, v in zip(q["kind"], q["s0"], q["s1"], q["sample"], q["cls"], q["vec"]):
        PRED.setdefault((arm, k, s, t, c, smp), []).append(v)
ns = pd.Series({k: len(v) for k, v in PRED.items()}); print("seeds per (model, move):"); print(ns.groupby(level=[0, 2, 3]).agg(["min", "max"]).to_string())
assert (ns == 3).all(), "every prediction needs the 3 seeds"
PRED = {k: np.mean(v, 0) for k, v in PRED.items()}
rows, an, gen = [], [], []
for s, t in MOVES:
    a0 = PREV[t]; w = pd.read_csv(f"{H}/deseq_time/{a0}__{t}__WT.csv", index_col=0)
    G_DESEQ = np.argsort(-np.abs(np.nan_to_num(w["stat"].reindex(pm.mouse.values).values)))[:NG]
    for L in LEVELS:
        Ra, Rs, Rt = REAL[(a0, L)], REAL[(s, L)], REAL[(t, L)]
        if min(sum(geno[x] == "WT" for x in R) for R in (Ra, Rs, Rt)) < 3:
            continue
        # Gene set: the 300 genes with the largest |DESeq2 statistic| of wild type over the interval (all cells of an animal pooled), one set
        # for every level. (The working script could also choose the genes by the wild-type change inside the level; the paper uses the
        # DESeq2 set, CLOCK_GENES=deseq_all in the working script, which is fixed here.)
        dfull = gmean(Rt, False) - gmean(Ra, False)
        G = G_DESEQ
        print(f"  gene set {t} {L}: overlap with the DESeq2 all-cell set {len(set(G) & set(G_DESEQ))}/{NG}; smallest |wild-type change| {np.abs(dfull[G]).min():.3f}", flush=True)
        Wt = gmean(Rt, False); d = (Wt - gmean(Ra, False))[G]; dd = float(d @ d); pos = lambda v: float(v[G] @ d) / dd
        vecs = {("real", "at t"): Rt, ("linear", "real at s"): Rs}
        for (arm, k, s0, t0, c, smp), v in PRED.items():
            if (s0, t0, c) == (s, t, L):
                vecs.setdefault((arm, k), {})[smp] = v
        for (arm, k) in [x for x in vecs if x[1] == "tok"]:      # wild-type animals exist only under the healthy token
            vecs[(arm, k)].update({x: v for x, v in vecs[(arm, "src")].items() if geno[x] == "WT"})
        if len(vecs) == 2:
            continue
        inp = {x: pos(v) for x, v in Rs.items()}
        for (arm, k), V in vecs.items():
            P = {x: pos(v) for x, v in V.items()}; wt = [x for x in P if geno[x] == "WT"]; mu = [x for x in P if geno[x] != "WT"]
            pw = np.array([P[x] for x in wt]); pmu = np.array([P[x] for x in mu])
            an += [dict(move=f"{s[3:]}->{t[3:]}", level=L, model=arm, input=k, animal=x, genotype=geno[x], position=v) for x, v in P.items()]
            p_beyond = np.nan
            if arm not in ("real", "linear"):
                xs = [x for x in P if x in inp]; b = np.polyfit([inp[x] for x in xs], [P[x] for x in xs], 1); res = {x: P[x] - np.polyval(b, inp[x]) for x in xs}
                p_beyond = mwu([res[x] for x in xs if geno[x] != "WT"], [res[x] for x in xs if geno[x] == "WT"])
                beyond = np.mean([res[x] for x in xs if geno[x] != "WT"]) - np.mean([res[x] for x in xs if geno[x] == "WT"])
            for g in genos:
                pg = np.array([P[x] for x in P if geno[x] == g])
                if len(pg) >= 2:
                    rows.append(dict(move=f"{s[3:]}->{t[3:]}", level=L, model=arm, input=k, genotype=g, n_mut=len(pg), n_wt=len(pw), shift=pg.mean() - pw.mean(),
                                     wt_sd=pw.std(ddof=1), p=mwu(pg, pw), pooled_shift=pmu.mean() - pw.mean(), p_pooled=mwu(pmu, pw), n_mut_all=len(pmu),
                                     beyond_input=beyond if arm not in ("real", "linear") else np.nan, p_beyond_input=p_beyond,
                                     wt_pred_minus_real=(pw.mean() - pos(Wt)) if arm not in ("real", "linear") else np.nan))
            diff = (gmean(V, True) - gmean(V, False))[G]
            gen.append(pd.DataFrame(dict(move=f"{s[3:]}->{t[3:]}", level=L, model=arm, input=k, gene=pm.human.values[G], mouse=pm.mouse.values[G], wt_change=d, diff=diff, contribution=diff * d / dd)))
R = pd.DataFrame(rows); R.to_csv(f"{OUT}/clockpred_genotype_deseqall.csv", index=False); pd.DataFrame(an).to_csv(f"{OUT}/clockpred_animals_deseqall.csv", index=False)
GN = pd.concat(gen); GN.to_csv(f"{OUT}/clockpred_genes_deseqall.csv", index=False)
out = []
for (mv, L), x in R.groupby(["move", "level"], sort=False):
    real = x[x.model == "real"].set_index("genotype")["shift"]
    for (arm, k), y in x.groupby(["model", "input"]):
        sh = y.set_index("genotype")["shift"].reindex(real.index); f = y.iloc[0]
        rec = dict(move=mv, level=L, model=arm, input=k, mean_shift=100 * sh.mean(), younger=int((sh < 0).sum()), geno_p05=int((y.p < 0.05).sum()), pooled_shift=100 * f.pooled_shift,
                   p_pooled=f.p_pooled, wt_sd=100 * f.wt_sd, beyond_input=100 * f.beyond_input, p_beyond_input=f.p_beyond_input, wt_pred_minus_real=100 * f.wt_pred_minus_real)
        if arm != "real":
            ok = sh.notna() & real.notna(); rec["r_real"] = pearsonr(sh[ok], real[ok])[0]; rec["mae"] = 100 * (sh - real).abs().mean()
        out.append(rec)
    out.append(dict(move=mv, level=L, model="no shift", input="-", mean_shift=0.0, mae=100 * real.abs().mean()))
O = pd.DataFrame(out); O.to_csv(f"{OUT}/clockpred_summary_deseqall.csv", index=False)
pd.set_option("display.width", 280); pd.set_option("display.max_rows", 300)
print("shifts in % of the interval that ends at t; negative = younger than wild type; p = Wilcoxon rank-sum; r over genotypes"); print(O.round(3).to_string(index=False))
print("\n== GENES: contributions to the shift (sum over the 300 genes = shift, %) ==")
for (mv, L), x in GN[GN.level != "Inhibitory Neurons"].groupby(["move", "level"], sort=False):
    C = x.pivot_table(index="gene", columns=["model", "input"], values="contribution") * 100; D = x.pivot_table(index="gene", columns=["model", "input"], values="diff")
    up = x[(x.model == "real")].set_index("gene").wt_change > 0; re, li = C[("real", "at t")], C[("linear", "real at s")]
    print(f"\n{mv} | {L}: {int(up.sum())} genes rise over the interval, {int((~up).sum())} fall")
    for col in C.columns:
        m = C[col]; txt = f"  {col[0]:7s} {col[1]:10s} shift {m.sum():+6.1f} = rising genes {m[up.reindex(m.index)].sum():+6.1f} + falling genes {m[~up.reindex(m.index)].sum():+6.1f}"
        if col[0] != "real":
            txt += f" | r with real over genes: contribution {pearsonr(m, re)[0]:.2f}, difference {pearsonr(D[col], D[('real', 'at t')])[0]:.2f}"
            if col[0] != "linear":
                txt += f" | change beyond the input: r(model - linear, real - linear) {pearsonr(m - li, re - li)[0]:.2f} (difference {pearsonr(D[col] - D[('linear', 'real at s')], D[('real', 'at t')] - D[('linear', 'real at s')])[0]:.2f})"
        print(txt)
    if ("wt", "src") in C.columns and mv.startswith("e14"):
        T = pd.DataFrame({"wt_change": x[x.model == "real"].set_index("gene").wt_change, "real": re, "model_wt": C[("wt", "src")], "linear": li}).round(2)
        print("  genes with the largest real contribution to the delay:"); print(T.sort_values("real").head(15).to_string())
        print("  genes where the model adds most beyond the input (model - linear):"); print(T.assign(added=(T.model_wt - T.linear).round(2)).sort_values("added").head(15).to_string())
print("CLOCKPRED_DONE")
