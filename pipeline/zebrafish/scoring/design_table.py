"""
Step 6 of methods/4b_01_zebrafish_atlas_and_designs.md. Design table of Figure 4D: number of cells of every condition (knockout x stage) and its role in the benchmark.
This is the table-building part of the function panel_a of an earlier version of the panel script; the drawing part is in
code/zebrafish/plot_fig4d_design.py.

A condition is labelled by the test whose target it is: 1_H1xS1 -> 'Held-out knockout x stage', 7_H4xS2 -> 'Later stages from
early ones', 3_H2xS1 -> 'Unseen knockout' (assigned in this order, a later label replaces an earlier one); all other
conditions are 'Training'. Rows: control first, then single knockouts, then double knockouts, each by name; stages 18 to 72 hpf.

Inputs:  $DEVO_PAPER_WORK/zebrafish/data/zscape_1925_lognorm.h5ad (steps 1 and 2 of methods/4b_01_zebrafish_atlas_and_designs.md), $DEVO_PAPER_WORK/zebrafish/splits/v3/tests.csv (step 4 of methods/4b_01_zebrafish_atlas_and_designs.md)
Outputs: $DEVO_PAPER_WORK/zebrafish/figure_tables/fig5_a_design.csv (stored as source_data/zebrafish/fig5_a_design.csv)
Usage: python pipeline/zebrafish/scoring/design_table.py
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "code"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))      # pipeline/zebrafish: zscape_common
from common.paths import DATA, WORK, SRC
import zscape_common as ZC
B = ZC.B
import os, pandas as pd
O = f'{B}/figure_tables'; os.makedirs(O, exist_ok=True)
TS = pd.read_csv(f'{B}/splits/v3/tests.csv')
ZC.adata(); cid = pd.Series(ZC._A['cid']).value_counts()
kos = sorted({c.split('@')[0] for c in cid.index if not c.startswith('control')}, key=lambda k: (('+' in k), k)); hs = [18, 24, 36, 48, 72]
lab = {}
for t in TS[TS.test == '1_H1xS1'].target: lab[t] = 'Held-out knockout x stage'
for t in TS[TS.test == '7_H4xS2'].target: lab[t] = 'Later stages from early ones'
for t in TS[TS.test == '3_H2xS1'].target: lab[t] = 'Unseen knockout'
rows = []
for i, k in enumerate(['control'] + kos):
    for j, h in enumerate(hs):
        c = f'{k}@{h}'
        if c not in cid.index: continue
        g = lab.get(c, 'Training'); rows.append(dict(condition=c, n_cells=int(cid[c]), design=g))
pd.DataFrame(rows).to_csv(f'{O}/fig5_a_design.csv', index=False); print('DESIGN_TABLE_DONE', len(rows))
