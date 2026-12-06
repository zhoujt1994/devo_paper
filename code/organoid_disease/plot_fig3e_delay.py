#!/usr/bin/env python
"""Figure 3E: developmental lag of excitatory neurons in mice with mutations in ASD-associated genes, real and predicted.

Position of a population on the wild-type time axis: projection of its mean expression on the wild-type change over the
interval (E14.5 to P4, or E14.5 to P14), on the 300 genes with the largest wild-type DESeq2 statistic. Shift = mutant mean
minus wild-type mean, as a percentage of the interval.
  real     measured mutant and wild-type cells at the scored stage
  Devo     model trained on wild-type development only; the scored stage is predicted from the E14.5 cells of each animal
  Linear   the E14.5 cells of each animal plus the wild-type change
One dot per genotype (11 genotypes); bar = mean, error bar = s.e.m. over genotypes.

Input   source_data/organoid_disease/clockpred_genotype_deseqall.csv   (rows with level == "Excitatory Neurons")
Output  panels/Figure3/fig3e_mutant_delay.pdf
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


def clean(ax):
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    ax.tick_params(labelsize=FS, length=2, pad=1)


G = pd.read_csv(SRC / "organoid_disease" / "clockpred_genotype_deseqall.csv"); G = G[G.level == "Excitatory Neurons"]
PALQ = {"real": "#333333", "Devo": "#2865FF", "Linear": "#CDD4C9"}
fig, axes = plt.subplots(1, 2, figsize=(2.9, 1.9), dpi=300, sharey=True); q = []
for ax, (mv, ttl) in zip(axes, (("e14->p4", "E14.5 to P4"), ("e14->p14", "E14.5 to P14"))):
    x = G[G.move == mv]
    # (label, model, input): real = measured cells at the scored stage; wt/src = wild-type-only model from each animal's E14.5 cells
    for i, (lab, m_, k_) in enumerate((("real", "real", "at t"), ("Devo", "wt", "src"), ("Linear", "linear", "real at s"))):
        v = 100 * x[(x.model == m_) & (x.input == k_)]["shift"].values
        ax.bar(i, v.mean(), yerr=v.std(ddof=1) / np.sqrt(len(v)), color=PALQ[lab], width=0.76, edgecolor="white", linewidth=0.6, capsize=1.6, error_kw=dict(lw=0.7))
        ax.scatter(i + np.random.RandomState(0).uniform(-0.2, 0.2, len(v)), v, s=5, color="0.45", zorder=5, linewidths=0); q.append((ttl, lab, round(v.mean(), 1), round(v.std(ddof=1) / np.sqrt(len(v)), 1), len(v)))
    ax.axhline(0, color="black", lw=0.4); ax.set_xlim(-0.5, 2.5); ax.set_xticks(range(3)); ax.set_xticklabels(["real", "Devo", "Linear"], rotation=90, fontsize=FS); ax.set_title(ttl, fontsize=FS, pad=2); clean(ax); ax.set_yticks([-15, -10, -5, 0])
axes[0].set_ylabel("mutant - wild type\n(% of interval)", fontsize=FS); fig.tight_layout(pad=0.3, w_pad=0.6)
pdf = out("Figure3", "fig3e_mutant_delay.pdf")
fig.savefig(pdf, transparent=True, dpi=300, bbox_inches="tight")
print("(interval, method, mean shift %, s.e.m., n genotypes):", q)
print(f"saved {pdf}")
