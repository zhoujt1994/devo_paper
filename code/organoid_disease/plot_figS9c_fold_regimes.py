#!/usr/bin/env python
"""Figure S9C: organoid five-fold benchmark by training regime, all 20 held-out studies.

Regimes of Devo, STATE and CellFlow
  from scratch  trained on organoids only, from random initialization (the models of Figure 3A)
  zero-shot     the embryo model of Figure 2, with no organoid training
  fine-tune     initialized from the embryo model, trained on the fold studies (0.80) and embryo data (0.20)
plus Linear (one-step panels only) and Copy.

    python plot_figS9c_fold_regimes.py                 Figure S9C: from scratch and zero-shot
    python plot_figS9c_fold_regimes.py with_finetune   all three regimes (not a panel of the paper; the Methods quote its numbers)

Checkpoint of every trained model: the rule of fold_grid.py. Bar = mean of the 20 study values (a study value = mean of the
data points of the study), error bar = s.e.m. over studies; no dots (n = 20).

Input   source_data/organoid_disease/fold_scores/ (through fold_summary.units)
        source_data/organoid_disease/fold_grid_studylevel.csv
Output  panels/FigureS9/figS9c_fold_regimes.pdf, .csv   (or figS9c_fold_regimes_with_finetune.*)
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import style  # noqa: F401
from common.paths import SRC, out

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

from fold_summary import units

STEP = dict(pd.read_csv(SRC / "organoid_disease" / "fold_grid_studylevel.csv")[["row", "step"]].values)      # regime -> method label of fold_summary

NOFT = not (len(sys.argv) > 1 and sys.argv[1] == "with_finetune")
MODELS = [("Devo", "from scratch"), ("Devo", "fine-tune"), ("Devo", "zero-shot"),
          ("STATE", "from scratch"), ("STATE", "fine-tune"), ("STATE", "zero-shot"),
          ("CellFlow", "from scratch"), ("CellFlow", "fine-tune"), ("CellFlow", "zero-shot")]
# the colour of Figure 3A for from scratch; lighter shades of the same hue for fine-tune and zero-shot
PAL = {("Devo", "from scratch"): "#2865FF", ("Devo", "fine-tune"): "#7FA3FF", ("Devo", "zero-shot"): "#BFD1FF",
       ("STATE", "from scratch"): "#c44e52", ("STATE", "fine-tune"): "#D47C7F", ("STATE", "zero-shot"): "#E3A9AB",
       ("CellFlow", "from scratch"): "#4c78a8", ("CellFlow", "fine-tune"): "#7A9CC0", ("CellFlow", "zero-shot"): "#A9C0D8",
       "Linear": "#CDD4C9", "Copy": "#C5CED6"}
if NOFT:
    MODELS = [(m, r) for r in ("from scratch", "zero-shot") for m in ("Devo", "STATE", "CellFlow")]   # three from scratch, then three zero-shot
SFX = "" if NOFT else "_with_finetune"
ONE = MODELS + ["Linear", "Copy"]
ITER = MODELS + ["Copy"]                              # no Linear bar in the iterative panels
PANELS = [("perCT", "onestep", "1-step per-CT", ONE), ("pop", "onestep", "1-step population", ONE),
          ("perCT", "rollout", "iterative per-CT", ITER), ("pop", "rollout", "iterative population", ITER)]
BARW = 0.76
NOFT_TITLE = {"1-step per-CT": "1-step per-CT delta", "1-step population": "1-step pop delta", "iterative per-CT": "iter per-CT delta", "iterative population": "iter pop delta"}


def label(m):
    return m if isinstance(m, str) else f"{m[0]} {m[1]}"


def values(m, mode, kind):
    if m == "Linear":
        meth = "Linear (ct)" if kind == "perCT" else "Linear (pop)"
    elif m == "Copy":
        meth = "Copy"
    else:
        meth = STEP[f"{m[0]} {m[1]}"]
    return units(mode, meth, kind).groupby(level="study").mean()


fig, axes = plt.subplots(2, 2, dpi=600, figsize=(3.9, 2.63) if NOFT else (5.6, 4.6))
rows = []
for ax, (kind, mode, title, labs) in zip(axes.ravel(), PANELS):
    x = np.arange(len(labs)); pts = [values(m, mode, kind) for m in labs]
    means = [p.mean() for p in pts]; sems = [p.std(ddof=1) / np.sqrt(len(p)) for p in pts]
    assert all(len(p) == 20 for p in pts), [(label(m), len(p)) for m, p in zip(labs, pts)]
    ax.bar(x, means, yerr=sems, color=[PAL[m] for m in labs], edgecolor="white", linewidth=0.6, width=BARW, capsize=1.4, error_kw=dict(lw=0.6))
    for j, p in enumerate(pts):
        m = labs[j]
        rows.append(dict(panel=title, method=label(m), step=("" if isinstance(m, str) else STEP[f"{m[0]} {m[1]}"]), n=len(p),
                         mean=means[j], sem=sems[j], values=";".join(f"{v:.4f}" for v in p.values)))
    ax.axhline(0, color="black", lw=0.4); ax.set_xlim(-0.5, len(labs) - 0.5)
    ax.set_title(NOFT_TITLE[title] if NOFT else title, fontsize=8.5, pad=2.5)
    ax.set_xticks(x); ax.set_xticklabels([(m if isinstance(m, str) else m[0]) if NOFT else label(m) for m in labs], fontsize=6.5, rotation=90)
    ax.tick_params(axis="y", labelsize=7.5, pad=1, length=2); ax.tick_params(axis="x", length=2, pad=1)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
for ax in axes[:, 0]:
    ax.set_ylabel("delta Pearson", fontsize=8.5)
if NOFT:      # key for the shades: dark = from scratch, light = zero-shot (the x labels name only the model)
    fig.legend(handles=[Patch(facecolor="#6b6b6b", label="from scratch"), Patch(facecolor="#c9c9c9", label="zero-shot")], loc="upper center", bbox_to_anchor=(0.5, 1.06), ncol=2, frameon=False, fontsize=7, handlelength=1, handleheight=0.8)
fig.tight_layout(pad=0.4, w_pad=1.0, h_pad=0.8)
pdf = out("FigureS9", f"figS9c_fold_regimes{SFX}.pdf")
fig.savefig(pdf, transparent=True, dpi=300, bbox_inches="tight")
T = pd.DataFrame(rows); T.to_csv(out("FigureS9", f"figS9c_fold_regimes{SFX}.csv"), index=False)
pd.set_option("display.width", 200); print(T.drop(columns="values").round(3).to_string(index=False))
print(f"saved {pdf}")
