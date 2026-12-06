#!/usr/bin/env python
"""Figure 2H: directing Devo toward a specified fate, from progenitors at successively earlier stages.

One axis per specified fate (hindbrain, first heart field; both are withheld cell types). The x position is
the difference in the developmental coordinate u between the source stage and E8.5a, and the tick label is
the source stage. Thin lines are the alternative fates, the thick line is their mean, and the error bar is
the s.e.m. over alternative fates.

Rows of the figure:
  landing_zmk   fraction of generated cells on the side of the specified fate. Marker genes are the union of
                the 20 top genes per fate; expression is z-scored across fates; the 30 genes with the largest
                difference between the two fates are used. The value is the mean over the two directions.
  travel        distance covered toward the real target centroid, as a fraction of the real separation.

Input   source_data/embryo/steer_split_hoct_symdrop_latae200r5_3seed.csv   (mean of three training seeds)
Output  panels/Figure2/fig2h_steer.pdf
"""
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import style  # noqa: F401  (sets the matplotlib defaults)
from common.paths import SRC, out

import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

CSV = SRC / "embryo" / "steer_split_hoct_symdrop_latae200r5_3seed.csv"
BLUE = "#2865FF"

# (column, y label, reference line)
METRICS = [("landing_zmk", "landed on the told fate\n(marker z-space; ceiling 0.97)", 0.5),
           ("travel",      "travel toward the real target\n(fraction of real separation)", 0.0)]


def main():
    df = pd.read_csv(CSV)
    anchors = sorted(df["anchor"].unique())
    cts = sorted(df["target"].unique())
    cmap = plt.get_cmap("tab20")
    ct_color = {c: cmap(i % 20) for i, c in enumerate(cts)}    # shared by both specified fates

    FS = 10
    fig, axes = plt.subplots(len(METRICS), len(anchors), figsize=(6, 4), dpi=600, squeeze=False)
    for ri, (met, ylab, chance) in enumerate(METRICS):
        for ci, anc in enumerate(anchors):
            ax = axes[ri][ci]
            sub = df[df["anchor"] == anc]
            for tg, d in sub.groupby("target"):
                d = d.sort_values("du")
                ax.plot(d["du"], d[met], "-o", color=ct_color[tg], ms=2.2, lw=0.8, alpha=0.85, zorder=2)
            m = sub.groupby("du")[met].agg(["mean", "sem"]).reset_index()
            ax.plot(m["du"], m["mean"], "-o", color=BLUE, ms=4.0, lw=2.2, zorder=5)
            ax.errorbar(m["du"], m["mean"], yerr=m["sem"].fillna(0), color=BLUE,
                        lw=0, elinewidth=0.8, capsize=1.6, zorder=5)
            ax.axhline(chance, color="0.6", lw=0.7, ls=":", zorder=1)
            if ri == 0:
                ax.set_title(f"forced: {anc}", fontsize=FS, pad=3)
            if ci == 0:
                ax.set_ylabel(ylab, fontsize=FS)
            if ri == len(METRICS) - 1:
                ax.set_xlabel("source stage", fontsize=FS)
            # Ticks sit at the source positions and are labelled by the source stage. The stage is the
            # trailing number of `dist_tag` (rNE8.0 -> E8.0). The two fates have different source ladders.
            lab = {}
            for r in sub.itertuples():
                mt = re.search(r"[\d.]+$", str(r.dist_tag))
                if mt:
                    lab[round(float(r.du), 6)] = "E" + mt.group(0)
            if lab:
                xs = sorted(lab)
                ax.set_xticks(xs)
                ax.set_xticklabels([lab[x] for x in xs] if ri == len(METRICS) - 1 else [],
                                   rotation=90, fontsize=FS)
            if ri == 0 and ci == 0:
                ax.set_yticks([0.5, 0.7, 0.9])
            ax.tick_params(labelsize=FS, length=2, pad=1)
            for sp in ("top", "right"):
                ax.spines[sp].set_visible(False)

    handles = ([Line2D([0], [0], color=BLUE, marker="o", ms=4, lw=2.2, label="mean over reachable CTs")] +
               [Line2D([0], [0], color=ct_color[c], marker="o", ms=3, lw=1, label=c[:22]) for c in cts])
    fig.tight_layout(pad=0.4, h_pad=0.7, w_pad=1.0)
    fig.legend(handles=handles, loc="center left", bbox_to_anchor=(1.0, 0.5), fontsize=FS - 2, frameon=False,
               title="target CT", title_fontsize=FS - 1, handlelength=1.2, labelspacing=0.35)
    pdf = out("Figure2", "fig2h_steer.pdf")
    fig.savefig(pdf, transparent=True, bbox_inches="tight")
    print(f"saved {pdf}")
    for met, _, _ in METRICS:
        print(f"  {met:12s} overall={df[met].mean():.3f}  "
              + "  ".join(f"{a}={df[df.anchor == a][met].mean():.3f}" for a in anchors))


if __name__ == "__main__":
    main()
