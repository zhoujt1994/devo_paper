#!/usr/bin/env python
"""Figure 3F, 3G, 3H, 3I and Figure S9D: an ASD condition token learned in human organoids, applied to mouse cortical cells.

The tokens are trained on human organoids only; no mouse mutant cell is used in training.

Effects, all per gene
  Mouse ASD      real effect of one mouse genotype at a stage: DESeq2 log2 fold change, mutant against wild type (11 genotypes)
  ASD            Devo with the ASD token: the same wild-type mouse cells of the stage are generated twice with the same sampling
                 noise, once with the ASD token and once with the healthy token; effect = difference of the two mean outputs
                 (three training seeds)
  Mock           the same with a token trained on pairs of control cells of the human ASD organoid study
  SCZ / PTHS     the same with a token trained on human schizophrenia / Pitt-Hopkins syndrome organoid pairs
  Organoid ASD   the effect of the knockouts in the human organoids: DESeq2 log2 fold change, paired by sequencing lane
Genes   tested genes of a stage = panel genes with adjusted P < 0.05 in at least two mouse genotypes at that stage and a finite
        fold change in all genotypes; comparisons with Organoid ASD also need a human estimate
Metrics (1) Pearson r with the real effect of each mouse genotype, over the tested genes
        (2) Pearson r with the radial glia-to-neuron axis = wild-type cortical-plate neurons minus wild-type radial glia at
            E14.5 (one vector for all stages)

Input   source_data/organoid_disease/asd/
          panel_human_mouse.tsv            gene panel, human symbol and mouse symbol
          mouse_genotypes.txt              the 11 mutant genotypes
          mouse_cortex_axis.csv            radial glia-to-neuron axis per panel gene
          mouse_deseq/<stage>__<genotype>__ALL.csv     DESeq2 of each genotype against wild type, all cells, panel genes
          organoid_asd_deseq_paired.csv    DESeq2 of the human organoid knockouts, panel genes
          token_effects/*.npz              mean generated expression per stage and token (one file per token model and seed)
          GO_Biological_Process_2023.gmt   gene sets for the enrichment analysis (not in the repository;
                                           download it, see methods/3_08_asd_token_effect.md)
Output  panels/Figure3/fig3f_asd_scatter.pdf          3F: per gene at E14.5, predicted effect against the mean mouse effect
        panels/Figure3/fig3gi_asd_r_and_axis.pdf      left axes = 3I (r with the axis), right axes = 3G (r with Mouse ASD), E14.5
        panels/Figure3/fig3h_gsea.pdf                 3H: enrichment of the Devo ASD effect at E14.5
        panels/FigureS9/figS9d_asd_axis_stages.pdf    both metrics at E14.5, P4 and P14; S9D shows the upper row at P4 and P14
        panels/Figure3/asd_metrics.csv, asd_gsea_devo.csv
Requires gseapy (tested with 1.3.1).
"""
import glob
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import style  # noqa: F401
from common.paths import SRC, out

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

IN = SRC / "organoid_disease" / "asd"; FS = 9
FIN = {}
pm = pd.read_csv(IN / "panel_human_mouse.tsv", sep="\t", header=None, names=["human", "mouse"]); r = lambda a, b: float(np.corrcoef(a, b)[0, 1])
genos = [g for g in (IN / "mouse_genotypes.txt").read_text().split("\n") if g]
_ax = pd.read_csv(IN / "mouse_cortex_axis.csv"); assert (_ax.human.values == pm.human.values).all()
axis = _ax.axis.values
hu = pd.read_csv(IN / "organoid_asd_deseq_paired.csv", index_col=0); human = hu.log2FoldChange.reindex(pm.human.values).values; hok = np.isfinite(human)
# Devo blue for the Devo ASD prediction; the other colours are not method colours of the benchmark figures
PAL = {"Mouse ASD": "#333333", "ASD": "#2865FF", "Mock": "#BDBDBD", "SCZ": "#8E6BBF", "PTHS": "#3AA6A0", "Organoid ASD": "#E6A23C"}


def tok(s, pat, tk="autism_only", A=True):
    """Token effect at stage s, one row per seed: mean output with the token minus mean output with the healthy token."""
    v = []
    for f in sorted(glob.glob(str(IN / "token_effects" / pat))):
        q = np.load(f); m = (q["s0"] == s) & ((q["kind"] == "A") if A else True); g = lambda t: q["vec"][m & (q["token"] == t)][0]; v.append(g(tk) - g("healthy"))
    return np.array(v)


def stage(s):
    DE = {g: pd.read_csv(IN / "mouse_deseq" / f"{s}__{g.replace('/', '')}__ALL.csv", index_col=0).reindex(pm.mouse.values) for g in genos}
    L2 = np.array([DE[g].log2FoldChange.values for g in genos]); nsig = np.array([(DE[g].padj.values < 0.05) for g in genos]).sum(0); U = (nsig >= 2) & np.isfinite(L2).all(0); FIN[s] = np.isfinite(L2).all(0)
    T = {"ASD": tok(s, "v2u_schw2_xsp_s*_step050000.npz"), "Mock": tok(s, "xspSHAM_s*.npz", "token", False), "SCZ": tok(s, "xspSCZ_s*.npz", "token", False), "PTHS": tok(s, "xspPTHS_s*.npz", "token", False)}
    assert all(len(v) == 3 for v in T.values()), {k: len(v) for k, v in T.items()}
    return L2, U, T


def clean(ax):
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    ax.tick_params(labelsize=FS, length=2, pad=1)


def bars(ax, groups):
    for i, (lab, v) in enumerate(groups):
        v = np.asarray(v, float)
        ax.bar(i, v.mean(), yerr=v.std(ddof=1) / np.sqrt(len(v)) if len(v) > 1 else 0, color=PAL[lab], width=0.76, edgecolor="white", linewidth=0.6, capsize=1.6, error_kw=dict(lw=0.7))
        if 1 < len(v):      # 3 seeds or 11 genotypes: every point is drawn
            ax.scatter(i + np.random.RandomState(0).uniform(-0.18, 0.18, len(v)), v, s=5, color="0.55" if lab == "Mouse ASD" else "0.12", zorder=5, linewidths=0)
    ax.axhline(0, color="black", lw=0.4); ax.set_xlim(-0.5, len(groups) - 0.5); ax.set_xticks(range(len(groups))); ax.set_xticklabels([g[0] for g in groups], rotation=90, fontsize=FS); clean(ax)


def metrics(s):
    Lm, U, T = stage(s); Uh = U & hok
    ax_g = [("Mouse ASD", [r(Lm[i][U], axis[U]) for i in range(len(genos))])] + [(k, [r(x[U], axis[U]) for x in T[k]]) for k in ("ASD", "Mock", "SCZ", "PTHS")] + [("Organoid ASD", [r(human[Uh], axis[Uh])])]
    re_g = [(k, [r(T[k].mean(0)[Uh], Lm[i][Uh]) for i in range(len(genos))]) for k in ("ASD", "Mock", "SCZ", "PTHS")] + [("Organoid ASD", [r(human[Uh], Lm[i][Uh]) for i in range(len(genos))])]
    return ax_g, re_g, int(U.sum()), int(Uh.sum()), (Lm, U, Uh, T)


rows, keep = [], {}
for s, nm in (("cx_e14", "E14.5"), ("cx_p4", "P4"), ("cx_p14", "P14")):
    ax_g, re_g, nU, nUh, extra = metrics(s); keep[nm] = (ax_g, re_g, nU, extra)
    for lab, v in ax_g:
        rows.append(dict(stage=nm, metric="r with the radial glia -> neuron axis", effect=lab, n=len(v), mean=np.mean(v), min=np.min(v), max=np.max(v), tested_genes=nU))
    for lab, v in re_g:
        rows.append(dict(stage=nm, metric="r with the real mouse effect", effect=lab, n=len(v), mean=np.mean(v), min=np.min(v), max=np.max(v), tested_genes=nUh))
M = pd.DataFrame(rows); M.to_csv(out("Figure3", "asd_metrics.csv"), index=False); pd.set_option("display.width", 200)
print(M.pivot_table(index=["metric", "effect"], columns="stage", values="mean", sort=False)[["E14.5", "P4", "P14"]].round(2).to_string()); print(M.groupby("stage", sort=False).tested_genes.max().to_dict())

# ---- Figure 3I (left) and 3G (right): E14.5
ax_g, re_g, nU, extra = keep["E14.5"]; fig, axes = plt.subplots(1, 2, figsize=(3.9, 2.0), dpi=300, gridspec_kw=dict(width_ratios=[6, 5]))
bars(axes[0], ax_g); axes[0].set_ylabel("r with the radial glia\nto neuron axis", fontsize=FS); axes[0].locator_params(axis="y", nbins=4)
bars(axes[1], re_g); axes[1].set_ylabel("r with Mouse ASD", fontsize=FS); axes[1].locator_params(axis="y", nbins=4); fig.tight_layout(pad=0.3, w_pad=1.0)
fig.savefig(out("Figure3", "fig3gi_asd_r_and_axis.pdf"), transparent=True, dpi=300, bbox_inches="tight")
plt.close(fig)
# ---- Figure S9D: the three stages
fig, axes = plt.subplots(2, 3, figsize=(5.6, 4.4), dpi=300, sharey="row")
for j, nm in enumerate(("E14.5", "P4", "P14")):
    ax_g, re_g, nU, _ = keep[nm]; bars(axes[0, j], ax_g); axes[0, j].set_title(f"{nm} ({nU} genes)", fontsize=FS, pad=2); axes[0, j].set_xticklabels([]); bars(axes[1, j], re_g)
axes[0, 0].set_ylabel("r with the radial glia\nto neuron axis", fontsize=FS); axes[1, 0].set_ylabel("r with Mouse ASD", fontsize=FS)
for a_ in axes[0]:
    a_.set_xticks(range(6)); a_.set_xticklabels([g[0] for g in keep["E14.5"][0]], rotation=90, fontsize=FS)
fig.tight_layout(pad=0.3, w_pad=0.6, h_pad=0.8)
fig.savefig(out("FigureS9", "figS9d_asd_axis_stages.pdf"), transparent=True, dpi=300, bbox_inches="tight")
plt.close(fig)
# ---- Figure 3F: per gene at E14.5, predicted effect against the mean fold change of the 11 genotypes; each predicted effect is z-scored over the tested genes
Lm, U, Uh, T = extra; x = Lm.mean(0)[Uh]; zs = lambda v: (v - v.mean()) / v.std(); fig, ax = plt.subplots(figsize=(2.4, 2.1), dpi=300); sc = []
for lab, y in (("Organoid ASD", human[Uh]), ("ASD", T["ASD"].mean(0)[Uh])):
    y = zs(y); b = np.polyfit(x, y, 1); ax.scatter(x, y, s=4, color=PAL[lab], alpha=0.6, linewidths=0, rasterized=True, zorder=3 if lab == "ASD" else 2)
    xs = np.array([x.min(), x.max()]); ax.plot(xs, np.polyval(b, xs), color=PAL[lab], lw=1.3, zorder=4, label=f"{'Devo ASD' if lab == 'ASD' else lab}: r = {r(x, y):.2f}"); sc.append((lab, round(r(x, y), 2)))
ax.axhline(0, color="0.5", lw=0.5); ax.axvline(0, color="0.5", lw=0.5); clean(ax); ax.locator_params(nbins=4); ax.set_ylim(-4, 5.5)
ax.set_xlabel("Mouse ASD effect at E14.5\n(log2 fold change,\nmean of 11 genotypes)", fontsize=FS); ax.set_ylabel("predicted effect (z)", fontsize=FS); ax.legend(fontsize=FS - 1, frameon=False, loc="upper left", handlelength=1, borderpad=0)
fig.savefig(out("Figure3", "fig3f_asd_scatter.pdf"), transparent=True, dpi=300, bbox_inches="tight")
plt.close(fig); print("scatter, shared effect on", int(Uh.sum()), "genes:", sc)
# ---- Figure 3H: preranked GSEA of the Devo ASD effect at E14.5 (all panel genes with a mouse fold change), horizontal bars
import gseapy
Ua = FIN["cx_e14"]; rk = pd.Series(T["ASD"].mean(0)[Ua], index=pm.human.values[Ua]); rk = rk[~rk.index.duplicated()].sort_values(ascending=False)
GMT = IN / "GO_Biological_Process_2023.gmt"
if not GMT.exists():
    sys.exit(f"missing {GMT}: download the Enrichr library GO_Biological_Process_2023 (see methods/3_08_asd_token_effect.md)")
g = gseapy.prerank(rnk=rk, gene_sets=str(GMT), min_size=15, max_size=500, permutation_num=1000, seed=0, outdir=None, verbose=False, threads=8).res2d
g = g.assign(NES=g.NES.astype(float), FDR=g["FDR q-val"].astype(float), term=g.Term.str.split(" \\(GO").str[0]).sort_values("NES"); g[["term", "NES", "FDR"]].to_csv(out("Figure3", "asd_gsea_devo.csv"), index=False)
gs = g[~g.term.str.contains("Kidney|Renal")]      # display choice: the kidney / renal development sets are not drawn; the full list is in asd_gsea_devo.csv
show = pd.concat([gs.head(4), gs.tail(4)]); fig, ax = plt.subplots(figsize=(2.2, 1.9), dpi=300)
ax.barh(range(len(show)), show.NES, color=[PAL["ASD"] if v > 0 else "#9DB7FF" for v in show.NES], height=0.76, edgecolor="white", linewidth=0.6)
ax.set_yticks(range(len(show))); ax.set_yticklabels([t[:34] + ("*" if q < 0.25 else "") for t, q in zip(show.term, show.FDR)], fontsize=FS - 2); ax.invert_yaxis()      # the sets that go down at the top
ax.axvline(0, color="black", lw=0.4); clean(ax); ax.set_xlabel("NES, Devo ASD effect", fontsize=FS); ax.locator_params(axis="x", nbins=4)
fig.savefig(out("Figure3", "fig3h_gsea.pdf"), transparent=True, dpi=300, bbox_inches="tight")
print(show[["term", "NES", "FDR"]].round(2).to_string(index=False)); print("sets at FDR < 0.25:", int((g.FDR < 0.25).sum()), "of", len(g), "| minimum FDR", round(float(g.FDR.min()), 3))
