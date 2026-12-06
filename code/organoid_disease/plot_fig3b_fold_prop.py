#!/usr/bin/env python
"""Figure 3B: cell-type composition of a held-out brain organoid study over culture, real against Devo rollout.

Counts come from the score tables of the five-fold benchmark: `n_real` = real cells of the cell type at the target day;
`n_gen` = generated cells that the scorer assigned to the cell type (vote of the 15 nearest real cells). Devo is the model of
Figure 3A (organoids only, random initialization, step 32,000); the fraction is the mean over training seeds 42, 1 and 2.
One-step prediction starts from the real cells of the preceding measured day; iterative prediction starts from the first
measured day of the study.

Input   source_data/organoid_disease/fold_scores/scores_{onestep,rollout}/<study>.csv
Output  panels/Figure3/fig3b_fold_composition.pdf           Uzquiano: real and Devo iterative (the panel of Figure 3B)
        panels/Figure3/fig3b_fold_composition_all20.pdf     all 20 held-out studies: real, Devo one-step, Devo iterative
        panels/Figure3/fig3b_fold_composition.csv           every drawn fraction
        panels/Figure3/fig3b_fold_composition_agreement.csv per (study, day): Pearson r over cell types and total variation
                                                            distance, for Devo, STATE and CellFlow (from scratch)
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import style  # noqa: F401
from common.paths import SRC, out

import numpy as np
import pandas as pd
import matplotlib as mpl
import matplotlib.pyplot as plt

from organoid_folds import STUDIES as ST, STUDY_NAME as NAME

SCORES = SRC / "organoid_disease" / "fold_scores"; FS = 9
# model names of the checkpoints of Figure 3A: Devo 32k, STATE 24k, CellFlow 90k
PAT = {"Devo": r"dA_f5la_{st}_s(42|1|2)_s032000_{sfx}", "STATE": r"f5stscratch24000_s\d+_{sfx}", "CellFlow": r"f5cfscratch90000_s\d+_{sfx}"}


def frac(st, mode, meth="Devo"):
    sfx = "1s" if mode == "onestep" else "ro"
    d = pd.read_csv(SCORES / f"scores_{mode}" / f"{st}.csv"); d = d[d.model.astype(str).str.fullmatch(PAT[meth].format(st=st, sfx=sfx))].copy()
    assert d.model.nunique() == 3, (st, mode, meth, d.model.unique())
    d["day"] = d.target.str.extract(r"_d(\d+)$").astype(int)
    g = d.pivot_table(index=["model", "day"], columns="cell_type", values="n_gen", aggfunc="first").fillna(0); g = g.div(g.sum(1), axis=0).groupby("day").mean()
    r = d[d.model == d.model.iloc[0]].pivot_table(index="day", columns="cell_type", values="n_real", aggfunc="first").fillna(0); r = r.div(r.sum(1), axis=0)
    return r, g


D, rows, q = {}, [], []
for st in ST:
    D[st] = {}
    D[st]["real"], D[st]["1-step"] = frac(st, "onestep"); _, D[st]["iterative"] = frac(st, "rollout")
    for k, t in D[st].items():
        rows.append(t.stack().rename("fraction").reset_index().assign(study=NAME[st], column=k))
    for meth in PAT:
        for mode, col in (("onestep", "1-step"), ("rollout", "iterative")):
            real, g = frac(st, mode, meth)
            cts_ = sorted(set(real.columns) | set(g.columns))
            a = real.reindex(columns=cts_).fillna(0); b = g.reindex(index=a.index, columns=cts_).fillna(0)
            for d_ in a.index:
                x, y = a.loc[d_].values, b.loc[d_].values
                q.append(dict(study=st, organ="brain" if st.startswith("brain_") else "non-brain", method=meth, column=col, day=d_,
                              r=np.corrcoef(x, y)[0, 1] if (x > 0).sum() >= 3 else np.nan, tv=0.5 * np.abs(x - y).sum()))
T = pd.concat(rows, ignore_index=True); T.to_csv(out("Figure3", "fig3b_fold_composition.csv"), index=False)
Q = pd.DataFrame(q); Q.to_csv(out("Figure3", "fig3b_fold_composition_agreement.csv"), index=False)
cts = sorted(T.cell_type.unique())
pal = [mpl.colormaps["tab20"](i) for i in range(20)] + [mpl.colormaps["tab20b"](i) for i in range(20)] + [mpl.colormaps["tab20c"](i) for i in range(20)]
COL = {c: pal[i % len(pal)] for i, c in enumerate(cts)}


def stack(ax, t, days):
    t = t.reindex(index=days, columns=cts).fillna(0); bot = np.zeros(len(days))
    for c in cts:
        ax.bar(range(len(days)), t[c].values, bottom=bot, color=COL[c], width=0.85, linewidth=0); bot += t[c].values
    ax.set_xlim(-0.6, len(days) - 0.4); ax.set_ylim(0, 1); ax.set_xticks(range(len(days))); ax.set_xticklabels(days, fontsize=FS - 2, rotation=90); ax.set_yticks([0, 1])
    ax.tick_params(labelsize=FS - 1, length=2, pad=1)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    return [c for c in cts if t[c].sum() > 0]


def legend(fig, used):
    h = [mpl.patches.Patch(color=COL[c], label=c) for c in cts if c in used]
    fig.legend(handles=h, fontsize=FS - 2, frameon=False, loc="center left", bbox_to_anchor=(1.0, 0.5), handlelength=1, handleheight=0.9, labelspacing=0.3, borderpad=0)


# Figure 3B: Uzquiano, real and Devo iterative
st = "brain_uzq"; days = D[st]["real"].index.tolist(); fig, axes = plt.subplots(1, 2, figsize=(4.4, 1.6), dpi=300, sharey=True); used = set()
for ax, (k, lab) in zip(axes, (("real", "real"), ("iterative", "Devo iterative"))):
    used |= set(stack(ax, D[st][k], days)); ax.set_title(lab, fontsize=FS, pad=3); ax.set_xlabel("day", fontsize=FS, labelpad=1)
axes[0].set_ylabel(NAME[st], fontsize=FS); legend(fig, used); fig.tight_layout(pad=0.3, w_pad=0.6)
fig.savefig(out("Figure3", "fig3b_fold_composition.pdf"), transparent=True, dpi=300, bbox_inches="tight")
plt.close(fig)
# all 20 studies
fig, axes = plt.subplots(len(ST), 3, figsize=(6.0, 1.05 * len(ST)), dpi=300, sharey=True); used = set()
for i, st in enumerate(ST):
    days = D[st]["real"].index.tolist()
    for j, k in enumerate(("real", "1-step", "iterative")):
        used |= set(stack(axes[i, j], D[st][k], days))
        if i == 0:
            axes[i, j].set_title({"real": "real", "1-step": "Devo 1-step", "iterative": "Devo iterative"}[k], fontsize=FS, pad=3)
    axes[i, 0].set_ylabel(NAME[st], fontsize=FS - 1)
for j in range(3):
    axes[-1, j].set_xlabel("day", fontsize=FS, labelpad=1)
legend(fig, used); fig.tight_layout(pad=0.3, w_pad=0.6, h_pad=0.5)
fig.savefig(out("Figure3", "fig3b_fold_composition_all20.pdf"), transparent=True, dpi=300, bbox_inches="tight")
pd.set_option("display.width", 200)
print(Q.pivot_table(index=["column", "method"], columns="organ", values="r", aggfunc="mean").round(3).to_string())
print(Q.groupby(["column", "method"])[["r", "tv"]].mean().round(3).to_string())
