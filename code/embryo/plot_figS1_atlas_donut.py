#!/usr/bin/env python
"""Figure S1: composition of the embryo atlas (1,760,998 cells of mouse, human and zebrafish).

Inner disc: cells per species. Outer ring: cells per developmental stage within each species, shaded from
dark to light. The text labels, the percentages and the key of the figure were added by hand.

    python code/embryo/plot_figS1_atlas_donut.py

The assembled figure differs from the table in two ways, both kept here:
  1. the mouse stages E7.0 and E8.0 have no wedge in the outer ring (their label in the source metadata,
     `E7` and `E8`, did not match the stage list of the drawing code), so the outer ring is normalised over
     1,729,568 cells and the inner disc over 1,760,998 cells;
  2. the human wedges are drawn in the order CS13-14, CS15-16, CS12.

Input   source_data/embryo/atlas_cell_counts.csv   (species, stage, n_cells)
Output  panels/FigureS1/figS1_atlas_donut.pdf
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import style  # noqa: F401  (sets the matplotlib defaults)
from common.paths import SRC, out

import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap


def gradient(base_color, n):
    """n colours from the base colour toward light gray."""
    cmap = LinearSegmentedColormap.from_list('grad_cmap', [base_color, '#F2F2F5'])
    return [cmap(i / n) for i in range(1, n + 1)]


t = pd.read_csv(SRC / "embryo" / "atlas_cell_counts.csv")       # rows are in chronological order
zf = t[t.species == "zebrafish"]
hu = t[t.species == "human"]
mo = t[t.species == "mouse"]
species_counts = [zf.n_cells.sum(), hu.n_cells.sum(), mo.n_cells.sum()]
# as in the assembled figure: human wedge order, and no wedge for mouse E7.0 and E8.0 (see the docstring)
hu = hu.set_index("stage").loc[["carnegie stage 13-14", "carnegie stage 15-16", "carnegie stage 12"]].reset_index()
mo = mo[~mo.stage.isin(["E7", "E8"])]
stage_counts = list(zf.n_cells) + list(hu.n_cells) + list(mo.n_cells)

inner_colors = ['#9F97B5', '#BD9391', '#91B7C7']                 # zebrafish, human, mouse
outer_colors = gradient('#9F97B5', len(zf)) + gradient('#750600', len(hu)) + gradient('#004562', len(mo))

fig, ax = plt.subplots(figsize=(6, 6), dpi=800)
ax.pie(species_counts, labels=None, colors=inner_colors, radius=0.68, wedgeprops=dict(edgecolor='w'))
ax.pie(stage_counts, labels=None, radius=1.0, colors=outer_colors, labeldistance=1.05,
       wedgeprops=dict(width=0.3, edgecolor='w'))
ax.set(aspect="equal", title='')
pdf = out("FigureS1", "figS1_atlas_donut.pdf")
fig.savefig(pdf, transparent=True)
print("saved", pdf)
print(pd.Series(species_counts, index=["zebrafish", "human", "mouse"]).to_string())
