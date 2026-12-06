"""Figure 5H to 5J: how Devo spatial uses the microenvironment (niche) of a cell in the aging brain.

  H  per cell type: reduction of the prediction error with the cell's own niche, against the niche of another cell of the same type
     and against the niche of another cell of the same type and region; open symbols have q >= 0.05
  I  Integrated Gradients attribution to niche genes: for the 4 cell types with the largest gain in H, the top 3 genes of each cell
     type by share of its absolute attribution (boxed, with the signed share in %)
  J  the genes of I by brain region: dot size = fraction of cells expressing, colour = mean expression scaled per gene to 0-1
     over regions

Input   source_data/aging/{a_celltype_gain.csv, e_celltype_top3_genes.csv, k_gene_region_dotplot.csv}
Output  panels/Figure5/{fig5h_celltype_gain, fig5i_top3_genes, fig5j_gene_region_dotplot}.{svg,pdf,png}
"""
import os, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))               # code/
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'aging'))     # paperstyle.py, page_style.py
from common.paths import SRC, out
import numpy as np, pandas as pd
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm, Normalize
from scipy.stats import spearmanr
import paperstyle as ps
from page_style import page_title                                # panel titles

ps.setup(); MM = ps.MM; FS = ps.FS; S = str(SRC / 'aging'); OUT = str(out('Figure5', 'x').parent)
SP_FILL, SP_EDGE = ps.METHOD['DEVO spatial']; GREY = ps.PASTEL['neutral_mid']
DIV = LinearSegmentedColormap.from_list('div', [ps.PASTEL['baseline_dark'], ps.PASTEL['baseline_soft'], '#F6F6F8', SP_FILL, SP_EDGE])
fmtp = lambda p: 'P < 1e-16' if p < 1e-16 else (f'P = {p:.1e}' if p < 0.001 else f'P = {p:.3f}')
out = {}


def finish(fig, key):
    ps.save(fig, f'{OUT}/{key}'); out[key] = ps.check_fonts(f'{OUT}/{key}.svg')


# H ── per cell type: gain over another cell's niche of the same type and of the same type AND region (pooled over both starts)
A = pd.read_csv(f'{S}/a_celltype_gain.csv')
order = A.sort_values('gain_type').celltype.tolist(); A = A.set_index('celltype').reindex(order); y = np.arange(len(order))
BL_FILL, BL_EDGE = ps.PASTEL['baseline_soft'], ps.PASTEL['baseline_dark']
fig, ax = plt.subplots(figsize=(56 * MM, 62 * MM))
ax.hlines(y, A.gain_region * 100, A.gain_type * 100, color=ps.PASTEL['neutral_light'], lw=1.2, zorder=1)
for col, qc, fill, edge in [('gain_type', 'q_type', SP_FILL, SP_EDGE), ('gain_region', 'q_region', BL_FILL, BL_EDGE)]:
    sig = (A[qc] < 0.05).values
    ax.scatter(A[col][sig] * 100, y[sig], s=13, color=fill, edgecolor=edge, lw=0.5, zorder=3)
    ax.scatter(A[col][~sig] * 100, y[~sig], s=13, color='white', edgecolor=edge, lw=0.6, zorder=3)
ax.axvline(0, color=GREY, lw=0.5, zorder=0)
ax.set_yticks(y); ax.set_yticklabels([c.replace('Neuron-', 'Neuron, ') for c in order])
ax.set_xlabel('Error reduction with own niche (%)'); ax.tick_params(axis='y', length=0)
h = [plt.Line2D([], [], marker='o', ls='', ms=3.6, color=SP_FILL, mec=SP_EDGE, mew=0.5, label='vs other cell, same type'),
     plt.Line2D([], [], marker='o', ls='', ms=3.6, color=BL_FILL, mec=BL_EDGE, mew=0.5, label='vs other cell, same type\nand region'),
     plt.Line2D([], [], marker='o', ls='', ms=3.6, color='white', mec=GREY, mew=0.6, label='q ≥ 0.05')]
ax.legend(handles=h, loc='lower right', handletextpad=0.2, borderaxespad=0.2)
page_title(fig, 'Prediction gain from own niche condition')
finish(fig, 'fig5h_celltype_gain')

# I ── each cell type's own top-3 niche genes; rows in the order of H (largest own-niche gain first), columns by first appearance
E2 = pd.read_csv(f'{S}/e_celltype_top3_genes.csv'); rows_e = order[::-1][:4]                 # the 4 cell types with the largest own-niche gain (H)
top3 = E2[E2.rank_in_type <= 3]; cols_e = []
for c in rows_e:
    for g in top3[top3.celltype == c].sort_values('rank_in_type').gene:
        if g not in cols_e: cols_e.append(g)
Mx = E2.pivot(index='celltype', columns='gene', values='signed_share').reindex(index=rows_e, columns=cols_e) * 100
Rk = E2.pivot(index='celltype', columns='gene', values='rank_in_type').reindex(index=rows_e, columns=cols_e)
v = np.nanmax(np.abs(Mx.values)); fig, ax = plt.subplots(figsize=(52 * MM, 28 * MM))
im = ax.imshow(Mx.values, cmap=DIV, norm=TwoSlopeNorm(0, -v, v), aspect='auto')
for i in range(Mx.shape[0]):
    for j in range(Mx.shape[1]):
        if Rk.values[i, j] <= 3:
            ax.add_patch(plt.Rectangle((j - 0.5, i - 0.5), 1, 1, fill=False, ec=ps.PASTEL['neutral_dark'], lw=0.7))
            val = Mx.values[i, j]
            ax.text(j, i, f'{val:.1f}'.replace('-0.0', '0.0'), ha='center', va='center', fontsize=FS['annot'],
                    color='white' if abs(val) > 0.6 * v else ps.PASTEL['neutral_dark'])
ax.set_xticks(range(len(cols_e))); ax.set_xticklabels(cols_e, rotation=90, fontstyle='italic')
ax.set_yticks(range(len(rows_e))); ax.set_yticklabels([c.replace('Neuron-', 'Neuron, ') for c in rows_e]); ax.tick_params(length=0)
for s in ax.spines.values(): s.set_visible(False)
cb = fig.colorbar(im, ax=ax, shrink=0.6, aspect=14, pad=0.02); cb.set_label('Signed attribution\n(% of cell type total)', fontsize=FS['legend'])
cb.ax.tick_params(labelsize=FS['tick'], length=2); cb.outline.set_linewidth(0.4)
page_title(fig, 'Top 3 attributed niche genes per cell type')   # boxed: the cell type's top 3
finish(fig, 'fig5i_top3_genes')

# J ── regional expression of the genes of I: dot size = fraction of cells expressing, colour = mean expression scaled per gene (0-1 over regions)
K = pd.read_csv(f'{S}/k_gene_region_dotplot.csv')
KG = ['Gfap', 'Thbs4', 'Slc17a7', 'Crym', 'Gad2']
RO = ['CTX_L1/MEN', 'CTX_L2/3', 'CTX_L4/5/6', 'STR_CP/ACB', 'STR_LS/NDB', 'CC/ACO', 'VEN']
RL = ['CTX L1/MEN', 'CTX L2/3', 'CTX L4–6', 'STR CP/ACB', 'STR LS/NDB', 'CC/ACO', 'VEN']
Me = K.pivot(index='gene', columns='region', values='mean_expr').reindex(index=KG, columns=RO)
Fr = K.pivot(index='gene', columns='region', values='frac_expr').reindex(index=KG, columns=RO)
Sc = Me.sub(Me.min(1), axis=0).div(Me.max(1) - Me.min(1), axis=0)
fig, ax = plt.subplots(figsize=(58 * MM, 34 * MM))
yy_, xx_ = np.meshgrid(np.arange(len(KG)), np.arange(len(RO)), indexing='ij')
smax = 60
ax.scatter(xx_.ravel(), yy_.ravel(), s=Fr.values.ravel() * smax, c=Sc.values.ravel(), cmap=ps.EXPR, vmin=0, vmax=1,
           edgecolor=ps.PASTEL['neutral_dark'], lw=0.3)
ax.set_xticks(range(len(RO))); ax.set_xticklabels(RL, rotation=45, ha='right')
ax.set_yticks(range(len(KG))); ax.set_yticklabels(KG, fontstyle='italic'); ax.invert_yaxis()
ax.set_xlim(-0.6, len(RO) - 0.4); ax.set_ylim(len(KG) - 0.5, -0.5); ax.tick_params(length=0)
for s in ax.spines.values(): s.set_visible(False)
sm = plt.cm.ScalarMappable(norm=Normalize(0, 1), cmap=ps.EXPR)
cb = fig.colorbar(sm, ax=ax, shrink=0.55, aspect=10, pad=0.02, anchor=(0, 1.0)); cb.set_label('Mean expression\n(scaled per gene)', fontsize=FS['legend'])
cb.ax.tick_params(labelsize=FS['tick'], length=2); cb.outline.set_linewidth(0.4)
hs = [plt.scatter([], [], s=f * smax, color=GREY, edgecolor=ps.PASTEL['neutral_dark'], lw=0.3) for f in (0.25, 0.5, 1.0)]
fig.legend(hs, ['25%', '50%', '100%'], title='Cells expressing', loc='lower left', bbox_to_anchor=(0.80, 0.0), labelspacing=0.6,
           handletextpad=0.2, title_fontsize=FS['legend'], borderaxespad=0.1)
finish(fig, 'fig5j_gene_region_dotplot')
for k, v in out.items(): print(k, 'fonts (pt):', v)
