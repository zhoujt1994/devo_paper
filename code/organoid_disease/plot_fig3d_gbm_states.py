#!/usr/bin/env python
"""Figure 3D: level of tumour cell-state programmes early and late in culture, in healthy organoids and glioblastoma organoids.

Programmes are the meta-modules of Neftel et al. 2019, restricted to the gene panel; cycling = G1/S and G2/M together. The
level of a programme in a sample is the mean log expression of its genes.
  healthy organoids   samples (study, day) of eight healthy brain organoid studies at days 10 to 21 (early) and 147 to 192 (late)
  tumour, real        three patients at week 2 and week 24
  tumour, Devo        the real week-2 cells of each patient moved to day 168 (mean of three training seeds)
  tumour, Linear      the linear trend of healthy organoids, fitted on all training days, applied to the same week-2 cells
All tumour lines start at the real week-2 level (mean of the three patients). Error bars: s.e.m. over patients (tumour) or
over healthy samples.

The file has six axes; Figure 3D shows the first row (cycling, MES1, AC-like).

Input   source_data/organoid_disease/gbm_state_levels_per_sample.csv
        one row per (programme, group, sample): programme level of the sample (`healthy_early`, `healthy_late`, `tumour_wk2`),
        or change of the programme level from week 2 (`tumour_change_real`, `tumour_change_devo`, `tumour_change_linear`)
Output  panels/Figure3/fig3d_gbm_states.pdf, fig3d_gbm_state_levels.csv
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import style  # noqa: F401
from common.paths import SRC, out

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

FS = 9; PAT = ["8165C", "8165PV", "8167"]
V = pd.read_csv(SRC / "organoid_disease" / "gbm_state_levels_per_sample.csv")
PROGRAMMES = list(dict.fromkeys(V.programme))      # file order: first row = programmes that Devo predicts, second row = the others


def clean(ax):
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    ax.tick_params(labelsize=FS, length=2, pad=1)


PALQ = {"healthy": "#777070", "real": "#333333", "Devo": "#2865FF", "Linear": "#CDD4C9"}
sem = lambda v: float(np.std(v, ddof=1) / np.sqrt(len(v)))
fig, axes = plt.subplots(2, 3, figsize=(4.3, 3.3), dpi=300, sharex=True); lv = []
for ax, k in zip(axes.ravel(), PROGRAMMES):
    d = V[V.programme == k]; grp = lambda g: d[d.group == g]
    he, hl = grp("healthy_early").value.values, grp("healthy_late").value.values
    w2 = grp("tumour_wk2").set_index("sample").value.reindex(PAT).values
    chg = {m: grp(f"tumour_change_{m}").set_index("sample").value.reindex(PAT).values for m in ("real", "devo", "linear")}
    s0 = np.mean(w2); end = {m: s0 + np.mean(chg[m]) for m in chg}
    lvl = {m: w2 + chg[m] for m in chg}; ek = dict(capsize=1.6, elinewidth=0.7, capthick=0.7)
    ax.errorbar([0, 1], [he.mean(), hl.mean()], yerr=[sem(he), sem(hl)], color=PALQ["healthy"], lw=1.6, marker="o", ms=3.5, label="healthy organoids", zorder=2, **ek)
    ax.errorbar([0, 1.05], [s0, end["linear"]], yerr=[0, sem(lvl["linear"])], color="#9FA89A", lw=1.3, ls=":", marker="s", ms=3, label="tumour, Linear", zorder=3, **ek)
    ax.errorbar([0, 1], [s0, end["real"]], yerr=[sem(w2), sem(lvl["real"])], color="0.1", lw=1.3, marker="o", ms=3, label="tumour, real", zorder=4, **ek)
    ax.errorbar([0, 0.95], [s0, end["devo"]], yerr=[0, sem(lvl["devo"])], color=PALQ["Devo"], lw=1.3, ls="--", marker="^", ms=3, label="tumour, Devo", zorder=5, **ek)
    ax.axhline(0, color="black", lw=0.4); ax.set_xticks([0, 1]); ax.set_xticklabels(["early", "late"], fontsize=FS); ax.set_xlim(-0.25, 1.25); ax.set_title(k.replace(" (hypoxia)", ", hypoxia"), fontsize=FS, pad=2); clean(ax); ax.locator_params(axis="y", nbins=4)
    lv.append(dict(programme=k, genes=int(d.genes.iloc[0]), n_healthy_early=len(he), n_healthy_late=len(hl), healthy_early=he.mean(), healthy_late=hl.mean(),
                   tumour_wk2=s0, tumour_wk24_real=end["real"], devo=end["devo"], linear=end["linear"]))
for a_ in axes[:, 0]:
    a_.set_ylabel("mean log expression", fontsize=FS)
axes[0, 2].legend(fontsize=FS - 2, frameon=False, loc="upper left", bbox_to_anchor=(1.0, 1.0), handlelength=1.8, borderpad=0, labelspacing=0.3); fig.tight_layout(pad=0.3, w_pad=0.5, h_pad=0.6)
pdf = out("Figure3", "fig3d_gbm_states.pdf")
fig.savefig(pdf, transparent=True, dpi=300, bbox_inches="tight")
LVT = pd.DataFrame(lv); LVT.to_csv(out("Figure3", "fig3d_gbm_state_levels.csv"), index=False); print(LVT.round(2).to_string(index=False))
print(f"saved {pdf}")
