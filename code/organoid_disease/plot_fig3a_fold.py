#!/usr/bin/env python
"""Figure 3A and Figure S9B: organoid five-fold benchmark, models trained on organoids from random initialization.

Twenty held-out studies (13 brain; 7 intestine, lung or pancreas) in five folds. One model per fold and method is trained on
the studies of the other folds. Methods: Devo, STATE, CellFlow (each at the checkpoint chosen by the rule of fold_grid.py),
Linear (one-step panels only) and Copy.

    python plot_fig3a_fold.py           Figure 3A: all 20 studies
    python plot_fig3a_fold.py split     Figure S9B: brain (13 studies) and non-brain (7 studies) in two rows

Four panels: one-step and iterative prediction, change scored within cell types (per-CT) or over all cells (population).
Bar = mean of the study values (a study value = mean of the data points of the study), error bar = s.e.m. over studies.
Dots are drawn only for bars with n <= 10 (the seven non-brain studies).

Input   source_data/organoid_disease/fold_scores/ (through fold_summary.units)
        source_data/organoid_disease/fold_grid_studylevel.csv (chosen checkpoint of each model)
Output  panels/Figure3/fig3a_fold_benchmark.pdf, .csv      or      panels/FigureS9/figS9b_fold_split.pdf, .csv
        The csv holds n, mean, s.e.m. and every study value of every bar.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import style  # noqa: F401
from common.paths import SRC, out

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from fold_summary import units

MODE = sys.argv[1] if len(sys.argv) > 1 else "study"
assert MODE in ("study", "split"), MODE

PAL = {"Devo": "#2865FF", "STATE": "#c44e52", "CellFlow": "#4c78a8", "Linear": "#CDD4C9", "Copy": "#C5CED6"}
# checkpoint of every trained model: one rule for all models (fold_grid.py)
_STEP = dict(pd.read_csv(SRC / "organoid_disease" / "fold_grid_studylevel.csv")[["row", "step"]].values)
METHOD = {"Devo": _STEP["Devo from scratch"], "STATE": _STEP["STATE from scratch"], "CellFlow": _STEP["CellFlow from scratch"], "Copy": "Copy"}
ONE = ["Devo", "STATE", "CellFlow", "Linear", "Copy"]
ITER = ["Devo", "STATE", "CellFlow", "Copy"]          # no Linear bar in the iterative panels
PANELS = [("perCT", "onestep", "1-step\nper-CT", ONE), ("pop", "onestep", "1-step\npopulation", ONE),
          ("perCT", "rollout", "iterative\nper-CT", ITER), ("pop", "rollout", "iterative\npopulation", ITER)]
BARW = 0.76; AXW_PER_BAR = 0.29 * 0.6; FIG_MARGIN = 1.5 * 0.6


def values(lab, mode, kind, keep):
    meth = METHOD.get(lab) or ("Linear (ct)" if kind == "perCT" else "Linear (pop)")
    u = units(mode, meth, kind)
    u = u[[keep(s) for s in u.index.get_level_values("study")]]
    return u.groupby(level="study").mean()


GROUPS = ([("all 20 studies", lambda s: True)] if MODE != "split" else
          [("brain, 13 studies", lambda s: s.startswith("brain_")), ("intestine / lung / pancreas, 7 studies", lambda s: not s.startswith("brain_"))])
nbar = [len(p[3]) for p in PANELS]
SPLIT_TITLE = {"1-step\nper-CT": "1-step per-CT delta", "1-step\npopulation": "1-step pop delta", "iterative\nper-CT": "iter per-CT delta", "iterative\npopulation": "iter pop delta"}
fig, axes = plt.subplots(len(GROUPS), 4, dpi=600, squeeze=False,
                         figsize=(1.2 * (AXW_PER_BAR * sum(nbar) + FIG_MARGIN), 0.72 * 2.15 * len(GROUPS) * (0.85 if MODE == "split" else 1.0)),
                         gridspec_kw={"width_ratios": nbar})
rows = []
for gi, (gname, keep) in enumerate(GROUPS):
    for ax, (kind, mode, title, labs) in zip(axes[gi], PANELS):
        x = np.arange(len(labs)); pts = [values(l, mode, kind, keep) for l in labs]
        means = [p.mean() for p in pts]; sems = [p.std(ddof=1) / np.sqrt(len(p)) for p in pts]
        ax.bar(x, means, yerr=sems, color=[PAL[l] for l in labs], edgecolor="white", linewidth=0.6, width=BARW, capsize=1.6, error_kw=dict(lw=0.7))
        # dots only for bars with n <= 10; every value is in the csv
        for j, p in enumerate(pts):
            if len(p) <= 10:
                ax.scatter(x[j] + np.random.RandomState(0).uniform(-0.16, 0.16, len(p)), p.values, s=4, color="0.12", zorder=5, linewidths=0, rasterized=True)
        for j, p in enumerate(pts):
            rows.append(dict(group=gname, panel=title.replace("\n", " "), method=labs[j], resolution="study",
                             n=len(p), studies=p.index.get_level_values("study").nunique(), mean=means[j], sem=sems[j],
                             values=";".join(f"{v:.4f}" for v in p.values)))
        ax.axhline(0, color="black", lw=0.4); ax.set_xlim(-0.5, len(labs) - 0.5)
        ax.set_title((title if MODE != "split" else SPLIT_TITLE[title]) if gi == 0 else "", fontsize=8.5 if MODE != "split" else 7.5, pad=2.5)
        ax.set_xticks(x); ax.set_xticklabels(labs if gi == len(GROUPS) - 1 else [], fontsize=8, rotation=90)
        ax.tick_params(axis="y", labelsize=8, pad=1, length=2); ax.tick_params(axis="x", length=2)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
    axes[gi][0].set_ylabel("delta Pearson" if MODE != "split" else ("brain (13)" if gname.startswith("brain") else "non-brain (7)") + "\ndelta Pearson", fontsize=8 if MODE == "split" else 9)
fig.tight_layout(pad=0.4, w_pad=1.0)
FIGURE, NAME = ("Figure3", "fig3a_fold_benchmark") if MODE == "study" else ("FigureS9", "figS9b_fold_split")
fig.savefig(out(FIGURE, f"{NAME}.pdf"), transparent=True, dpi=300, bbox_inches="tight")
T = pd.DataFrame(rows); T.to_csv(out(FIGURE, f"{NAME}.csv"), index=False)
pd.set_option("display.width", 200); print(T.drop(columns="values").round(3).to_string(index=False))
print(f"saved {out(FIGURE, NAME + '.pdf')}")
