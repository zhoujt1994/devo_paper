#!/usr/bin/env python
"""Figure 3C: predicted change of glioblastoma organoids over culture, Devo against the healthy linear trend.

Three patients with samples at week 2 and week 24. Change = population mean at week 24 minus week 2, log expression. Devo
moves the real week-2 cells of a patient to day 168 (mean of three training seeds); Linear applies the linear trend of
healthy organoids to the same cells. Three linear variants were scored; the one with the highest mean r on the per-patient
top-50 genes is drawn (selected below from the table).

The file has three axes; Figure 3C is the middle one.
  left     r between predicted and real change over the 50 genes with the largest rank-sum statistic of each patient
  middle   the same over the genes with a consistent change (DESeq2 ~ patient + time, adjusted P < 0.05, in the gene panel)
  right    share of the genes with the correct direction among genes whose real change is opposite to the healthy trend
Bar = mean of three patients, error bar = s.e.m.; every patient is a dot, and a line joins the same patient.

Input   source_data/organoid_disease/gbm_scores.csv, gbm_specific.csv
Output  panels/Figure3/fig3c_gbm_devo_vs_linear.pdf
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import style  # noqa: F401
from common.paths import SRC, out

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

FS = 9
LIN = {"dtlinpop": "linear, all training days", "dtlinthr15pop": "linear, nearby days", "dtlintgt15pop": "linear, days near the target"}
R = pd.read_csv(SRC / "organoid_disease" / "gbm_scores.csv")
SP = pd.read_csv(SRC / "organoid_disease" / "gbm_specific.csv")
best = max(LIN, key=lambda k: R[R.genes == "own patient, rank-sum top 50"][f"{k}_r"].mean())
print("strongest linear baseline on the per-patient genes:", best, LIN[best])


def clean(ax):
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    ax.tick_params(labelsize=FS - 1, length=2, pad=1)


PALQ = {"Devo": "#2865FF", "Linear": "#CDD4C9"}; quant = [("own patient,\ntop 50", "own patient, rank-sum top 50"), ("consistent\ngenes", "consistent, DESeq2")]
fig, axes = plt.subplots(1, 3, figsize=(3.6, 1.9), dpi=300)
for ax, (ttl, gname) in zip(axes[:2], quant):
    x = R[R.genes == gname]
    vv = [x["devo_r"].values, x[f"{best}_r"].values]
    for i, (lab, v) in enumerate(zip(("Devo", "Linear"), vv)):
        ax.bar(i, v.mean(), yerr=v.std(ddof=1) / np.sqrt(len(v)), color=PALQ[lab], width=0.76, edgecolor="white", linewidth=0.6, capsize=1.6, error_kw=dict(lw=0.7))
        ax.scatter(np.full(len(v), i), v, s=6, color="0.12", zorder=5, linewidths=0)
    for a_, b_ in zip(*vv):                                    # one line per patient
        ax.plot([0, 1], [a_, b_], color="0.35", lw=0.5, zorder=4)
    ax.axhline(0, color="black", lw=0.4); ax.set_xlim(-0.5, 1.5); ax.set_xticks([0, 1]); ax.set_xticklabels(["Devo", "Linear"], rotation=90, fontsize=FS); ax.set_title(ttl, fontsize=FS, pad=2); clean(ax); ax.tick_params(labelsize=FS)
    print(ttl.replace("\n", " "), "| n genes", x.n.tolist(), "| Devo r", x.devo_r.round(3).tolist(), "| Linear r", x[f"{best}_r"].round(3).tolist())
axes[0].set_ylabel("delta Pearson", fontsize=FS); ax = axes[2]; x = SP[SP.genes.str.startswith("own")]
vv = [100 * x.devo_right_specific.values, np.zeros(len(x))]
for i, (lab, v) in enumerate(zip(("Devo", "Linear"), vv)):
    ax.bar(i, v.mean(), color=PALQ[lab], width=0.76, edgecolor="white", linewidth=0.6); ax.scatter(np.full(len(v), i), v, s=6, color="0.12", zorder=5, linewidths=0)
for a_, b_ in zip(*vv):
    ax.plot([0, 1], [a_, b_], color="0.35", lw=0.5, zorder=4)
ax.axhline(50, color="0.4", lw=0.6, ls="--"); ax.text(1.45, 52, "coin flip", fontsize=FS - 2, ha="right", va="bottom", color="0.3"); ax.set_xlim(-0.5, 1.5); ax.set_ylim(0, 100); ax.set_xticks([0, 1]); ax.set_xticklabels(["Devo", "Linear"], rotation=90, fontsize=FS); ax.set_title("genes where the\nhealthy trend is wrong", fontsize=FS, pad=2)
ax.set_ylabel("correct direction (%)", fontsize=FS); clean(ax); ax.tick_params(labelsize=FS); fig.tight_layout(pad=0.3, w_pad=0.8)
pdf = out("Figure3", "fig3c_gbm_devo_vs_linear.pdf")
fig.savefig(pdf, transparent=True, dpi=300, bbox_inches="tight")
print(f"saved {pdf}")
