#!/usr/bin/env python
"""Figure 4D: design of the zebrafish knockout atlas (ZSCAPE) and the two held-out designs of Figure 4.

Grid of 5 stages (rows) x 23 knockouts (columns). One filled square per knockout x stage combination that was profiled
(71 combinations). Two files are written: all sampled combinations in one color, and the same grid with the held-out
combinations colored (test 1_H1xS1 = held-out knockout x stage, 15 combinations; test 7_H4xS2 = held-out later stages,
8 combinations). A combination that is held out in both designs is split along the diagonal.

Input   source_data/zebrafish/fig5_a_design.csv   conditions of the atlas with their cell numbers
        source_data/zebrafish/tests.csv           targets of every held-out design
Output  panels/Figure4/fig4d_design.pdf, fig4d_design_heldout.pdf, fig4d_design.csv (plotted table)
"""
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, Polygon

from zs_common import DATA, out

D = pd.read_csv(DATA / 'fig5_a_design.csv')
TS = pd.read_csv(DATA / 'tests.csv')
conds = {c for c in D.condition if not c.startswith('control')}
kos = sorted({c.split('@')[0] for c in conds}, key=lambda k: (('+' in k), k))     # single knockouts first, then double
hs = [18, 24, 36, 48, 72]
assert len(kos) == 23 and len(conds) == 71, (len(kos), len(conds))
H1 = set(TS[TS.test == '1_H1xS1'].target)
H4 = set(TS[TS.test == '7_H4xS2'].target)
assert len(H1) == 15 and len(H4) == 8 and H1 <= conds and H4 <= conds
C_S, C_H1, C_H4 = '#8FA3B8', '#2865FF', '#E39B2D'
W = 0.88     # side of a square, in units of one grid cell


def draw(heldout, name):
    fig, ax = plt.subplots(figsize=(0.19 * len(kos) + 0.6, 0.19 * len(hs) + 1.1))
    for j, k in enumerate(kos):
        for i, h in enumerate(hs):
            c = f'{k}@{h}'
            if c not in conds:
                continue
            x0, y0 = j - W / 2, i - W / 2
            if heldout and c in H1 and c in H4:
                ax.add_patch(Polygon([(x0, y0), (x0 + W, y0), (x0, y0 + W)], color=C_H1, lw=0))
                ax.add_patch(Polygon([(x0 + W, y0), (x0 + W, y0 + W), (x0, y0 + W)], color=C_H4, lw=0))
            else:
                col = C_H1 if (heldout and c in H1) else C_H4 if (heldout and c in H4) else C_S
                ax.add_patch(Rectangle((x0, y0), W, W, color=col, lw=0))
    ax.set_xlim(-0.5, len(kos) - 0.5)
    ax.set_ylim(len(hs) - 0.5, -0.5)
    ax.set_aspect('equal')
    ax.set_xticks(range(len(kos)))
    ax.set_xticklabels(kos, rotation=90, fontstyle='italic', fontsize=8)
    ax.set_yticks(range(len(hs)))
    ax.set_yticklabels(hs)
    ax.set_ylabel('Stage (hpf)')
    ax.xaxis.tick_top()
    ax.tick_params(length=0)
    ax.spines['top'].set_visible(True)
    ax.spines['right'].set_visible(True)
    if heldout:
        hd = [Rectangle((0, 0), 1, 1, color=c) for c in (C_S, C_H1, C_H4)]
        ax.legend(hd, ['Training', 'Held-out knockout x stage', 'Held-out later stages'], frameon=False, fontsize=8, ncol=3,
                  loc='upper center', bbox_to_anchor=(0.5, -0.02), handlelength=0.8, handleheight=0.8, columnspacing=1.2,
                  handletextpad=0.4)
    pdf = out('Figure4', f'{name}.pdf')
    fig.savefig(pdf, transparent=True, dpi=300, bbox_inches='tight')
    plt.close(fig)
    print('saved', pdf)


draw(False, 'fig4d_design')
draw(True, 'fig4d_design_heldout')
T = pd.DataFrame([dict(knockout=c.split('@')[0], hpf=int(c.split('@')[1]), condition=c, held_out_knockout_x_stage=c in H1,
                       held_out_later_stage=c in H4) for c in sorted(conds)]).merge(D[['condition', 'n_cells']], on='condition')
T.to_csv(out('Figure4', 'fig4d_design.csv'), index=False)
print(len(T), 'combinations;', T.groupby('hpf').size().to_dict(), '; single', sum('+' not in k for k in kos),
      'double', sum('+' in k for k in kos))
