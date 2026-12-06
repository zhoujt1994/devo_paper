#!/usr/bin/env python
"""Figure 2B, C: accuracy of the predicted expression change at held-out stages, all methods.

Four axes. Left two (panel B): one-step prediction, change within cell types and change of the whole population,
ten methods. Right two (panel C): the same two scores under rollout (iterative prediction), for the four
methods that can take their own output as input. Bars are means over data points and error bars are the s.e.m.;
dots are drawn when a bar has at most 10 data points. A data point is a (held-out stage, cell type) pair for
the per-cell-type score and a held-out stage for the population score. Devo, STATE and CellFlow are averaged
over three training seeds within each data point.

    python plot_fig2bc_bar.py                    # mouse and zebrafish stages pooled (the version in the figure)
    python plot_fig2bc_bar.py --species mouse    # mouse stages only

Input   source_data/embryo/model_cache/   (Task 1 columns of group g1_T1T5; Task 2 columns of g2_T2T6)
Output  panels/Figure2/fig2bc_bar_<pooled_species|mouse>.pdf and .csv (n, mean, s.e.m. and values of every bar)
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import style  # noqa: F401
from common.paths import out

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

import score_cache as S
import seed_groups as SG

# name in the score cache -> name in the figure, in the order of the bars
MODELS = [("Devo (latent)",           "Devo"),
          ("STATE-expr (rp)",         "STATE"),
          ("CellFlow-gene (rp)",      "CellFlow"),
          ("[textgen] C2S zero-shot", "C2S"),
          ("[textgen] InstructCell",  "InstructCell"),
          ("Linear sc (all traj)",    "Linear sc"),
          ("1-NN (cell retrieval)",   "1-NN cell"),
          ("Resample",                "Resample"),
          ("Copy",                    "Copy"),
          ("Mean (bulk)",             "Mean")]

# Rollout is defined only for methods that can take their own output as input.
ITER_MODELS = ["Devo", "STATE", "CellFlow", "Copy"]

PAL = {"Devo": "#2865FF", "STATE": "#c44e52", "CellFlow": "#4c78a8",
       "C2S": "#5e8063", "InstructCell": "#b5e3f5", "Linear sc": "#CDD4C9",
       "1-NN cell": "#9FA89A", "Resample": "#b3bcc4",
       "Copy": "#C5CED6", "Mean": "#777070"}

# (cache column, title, subset of methods). Each axis gets a width proportional to its number of bars, so a
# bar has the same physical width in all four axes.
METRICS = [("Task1_1step_perCT_delta", "1-step per-CT delta",  None),
           ("Task1_1step_pop_delta",   "1-step population delta", None),
           ("Task1_Iter_perCT_delta",  "iterative\nper-CT delta",  ITER_MODELS),
           ("Task1_Iter_pop_delta",    "iterative\npopulation delta", ITER_MODELS)]
BARW = 0.76
AXW_PER_BAR = 0.29 * 0.6      # inches of axis per bar; plot_fig2f_ctalign.py imports this value
FIG_MARGIN = 1.5 * 0.6


def load(species):
    """Data points of the drawn metrics. The Devo models are read in their deployed conditioning mode."""
    d = SG.collapse(S.load(mode="dep", group="g1_T1T5"))
    d["species"] = "mouse"
    if species == "pooled":
        # the zebrafish data points (Task 2) are added to the mouse data points of the same metric
        z = SG.collapse(S.load(mode="dep", group="g2_T2T6"))
        z = z[z["column"].str.startswith("Task2_")].copy()
        z["column"] = z["column"].str.replace("Task2_", "Task1_", n=1)
        z["species"] = "zebrafish"
        d = pd.concat([d, z], ignore_index=True)
    return d


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--species", default="pooled", choices=["pooled", "mouse"])
    a = ap.parse_args()
    name = "fig2bc_bar_pooled_species" if a.species == "pooled" else "fig2bc_bar_mouse"

    df = load(a.species)
    rec = []
    nbar = [len(sub) if sub else len(MODELS) for _, _, sub in METRICS]
    fig, axes = plt.subplots(1, len(METRICS), dpi=600,
                             figsize=(AXW_PER_BAR * sum(nbar) + FIG_MARGIN, 2.15),
                             gridspec_kw={"width_ratios": nbar})
    for ax, (col, mlab, sub) in zip(axes, METRICS):
        rows = [(cn, lb) for cn, lb in MODELS if sub is None or lb in sub]
        labs = [lb for _, lb in rows]
        x = np.arange(len(labs))
        means, sems, pts = [], [], []
        for cache_name, lab in rows:
            sel = df[(df["model"] == cache_name) & (df["column"] == col)]
            v = sel["value"].astype(float).values
            v = v[~np.isnan(v)]
            means.append(np.mean(v) if len(v) else np.nan)
            sems.append(np.std(v, ddof=1) / np.sqrt(len(v)) if len(v) > 1 else 0.0)
            pts.append(v)
            sp = sel.dropna(subset=["value"])["species"].value_counts()
            rec.append(dict(panel=mlab.replace("\n", " "), method=lab, n=len(v),
                            n_mouse=int(sp.get("mouse", 0)), n_zebrafish=int(sp.get("zebrafish", 0)),
                            mean=means[-1], sem=sems[-1], dots_drawn=bool(1 < len(v) <= 10),
                            values=";".join(f"{t:.4f}" for t in v)))
        ax.bar(x, means, yerr=sems, color=[PAL[lb] for lb in labs], edgecolor="white",
               linewidth=0.6, width=BARW, capsize=1.6, error_kw=dict(lw=0.7))
        for j, v in enumerate(pts):                      # every data point when a bar has at most 10
            if 1 < len(v) <= 10:
                off = np.random.RandomState(0).uniform(-0.16, 0.16, len(v))
                ax.scatter(x[j] + off, v, s=5, color="0.12", zorder=5, linewidths=0)
        ax.axhline(0, color="black", lw=0.4)
        ax.set_xlim(-0.5, len(labs) - 0.5)
        ax.set_title(mlab, fontsize=8.5, pad=2.5)
        ax.set_xticks(x)
        ax.set_xticklabels(labs, fontsize=8, rotation=90)
        ax.tick_params(axis="y", labelsize=8, pad=1, length=2)
        ax.tick_params(axis="x", length=2)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
    axes[0].set_ylabel("delta Pearson", fontsize=9)
    fig.tight_layout(pad=0.4, w_pad=1.0)
    pdf = out("Figure2", f"{name}.pdf")
    fig.savefig(pdf, transparent=True, bbox_inches="tight")
    pd.DataFrame(rec).to_csv(out("Figure2", f"{name}.csv"), index=False)
    print(f"saved {pdf}")
    for col, mlab, sub in METRICS:
        s = {lab: round(float(df[(df.model == cn) & (df.column == col)]["value"].mean()), 3)
             for cn, lab in MODELS if sub is None or lab in sub}
        print(f"  {mlab!r}: {s}")


if __name__ == "__main__":
    main()
