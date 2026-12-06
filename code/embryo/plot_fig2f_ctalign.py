#!/usr/bin/env python
"""Figure 2F: agreement of the generated cell-type transitions with the optimal-transport reference, rollout.

Two rows (mouse, zebrafish) and four columns: row-wise Pearson correlation and top-1 agreement of the
transition map (source cell type -> target cell type), over all transitions and after removal of the
transitions that keep the cell type (off-diagonal). Bars are means over held-out stage pairs and error bars
are the s.e.m.; every stage pair is drawn as a dot. Devo, STATE and CellFlow are averaged over three training
seeds within each stage pair.

Input   source_data/embryo/model_cache/   (columns Task5_Iter_* of group g1_T1T5 and Task6_Iter_* of g2_T2T6)
Output  panels/Figure2/fig2f_ctalign_rollout.pdf
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import style  # noqa: F401
from common.paths import out

import numpy as np
import matplotlib.pyplot as plt

import score_cache as S
import seed_groups as SG
from plot_fig2bc_bar import AXW_PER_BAR, FIG_MARGIN     # same axis width per bar as panels B and C

MODELS = [("Devo (latent)", "Devo"), ("STATE-expr (rp)", "STATE"),
          ("CellFlow-gene (rp)", "CellFlow"), ("Copy", "Copy")]
PAL = {"Devo": "#2865FF", "STATE": "#c44e52", "CellFlow": "#4c78a8", "Copy": "#C5CED6"}

# rows: (task prefix of the cache column, task group, label)
SPECIES = [("Task5", "g1_T1T5", "Mouse"), ("Task6", "g2_T2T6", "Zebrafish")]
# columns: (metric family, measure, title)
COLS = [("ctmap",   "row_r", "CT->CT map vs OT\n(row-wise Pearson)"),
        ("ctmap",   "top1",  "top-1 fate\nagreement vs OT"),
        ("offdiag", "row_r", "off-diagonal\n(row-wise Pearson)"),
        ("offdiag", "top1",  "off-diagonal\ntop-1 agreement")]
LABEL_MARGIN = 0.40           # extra figure width (inches) for the two-line y label


def main():
    labs = [lb for _, lb in MODELS]
    x = np.arange(len(labs))
    FS = 9
    fig, axes = plt.subplots(len(SPECIES), len(COLS), dpi=600, squeeze=False,
                             figsize=((AXW_PER_BAR * len(COLS) * len(MODELS) + FIG_MARGIN
                                       + LABEL_MARGIN) * 1.2, 2.8))
    summary = []
    for ri, (task, grp, sp) in enumerate(SPECIES):
        df = SG.collapse(S.load(mode="dep", group=grp))
        for ci, (fam, met, clab) in enumerate(COLS):
            ax = axes[ri][ci]
            col = f"{task}_Iter_{fam}_{met}"
            means, sems, pts = [], [], []
            for cn, lab in MODELS:
                v = df[(df.model == cn) & (df.column == col)]["value"].astype(float).values
                v = v[~np.isnan(v)]
                means.append(np.mean(v) if len(v) else np.nan)
                sems.append(np.std(v, ddof=1) / np.sqrt(len(v)) if len(v) > 1 else 0.0)
                pts.append(v)
            summary.append((sp, col, {lb: (round(float(m), 3), len(p)) for lb, m, p in zip(labs, means, pts)}))
            ax.bar(x, means, yerr=sems, color=[PAL[lb] for lb in labs], edgecolor="white",
                   linewidth=0.6, width=0.76, capsize=1.8, error_kw=dict(lw=0.7))
            for j, v in enumerate(pts):                  # one dot per stage pair
                if 1 < len(v) <= 10:
                    off = np.random.RandomState(0).uniform(-0.16, 0.16, len(v))
                    ax.scatter(x[j] + off, v, s=6, color="0.12", zorder=5, linewidths=0)
            ax.axhline(0, color="black", lw=0.4)
            if ri == 0:
                ax.set_title(clab, fontsize=FS, pad=3)
            ax.set_xticks(x)
            ax.set_xticklabels(labs if ri == len(SPECIES) - 1 else [""] * len(labs),
                               fontsize=FS - 1, rotation=90)
            if ci == 0:
                ax.set_ylabel(f"{sp}\n(mean over day-pairs)", fontsize=FS)
            ax.tick_params(axis="y", labelsize=FS - 1, pad=1, length=2)
            ax.tick_params(axis="x", length=2)
            for s in ("top", "right"):
                ax.spines[s].set_visible(False)
    fig.tight_layout(pad=0.4, h_pad=0.6, w_pad=0.9)
    pdf = out("Figure2", "fig2f_ctalign_rollout.pdf")
    fig.savefig(pdf, transparent=True, bbox_inches="tight")
    print(f"saved {pdf}")
    for sp, col, v in summary:                           # method: (mean, number of stage pairs)
        print(f"  {sp:9s} {col:28s} {v}")


if __name__ == "__main__":
    main()
