"""Figure 6F: how well the change of each gene from precursor to LUAD is explained by spots with similar surroundings, for the
raw mean of the neighbouring spots (x) and for the learned niche embedding of Devo spatial (y).

Score: kNN R^2 (k = 30, cosine, the spot itself excluded) of the real change (LUAD - source) within each held-out patient, mean
over the patients P1, P3 and P10 (n_niche_projection_pergene.csv). Colour = delta R^2 (learned - raw). Inset: % of genes above the
diagonal for the curated progression genes and structural genes (PROG, STRUCT below).

Input   source_data/lung/n_niche_projection_pergene.csv
Output  panels/Figure6/fig6f_niche_embedding.{svg,pdf,png}; the drawn per-gene values are written to
        panels/Figure6/q_niche_proj_scatter.csv (a copy is in source_data/lung/)
"""
import os, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))               # code/
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'aging'))     # paperstyle.py, page_style.py
from common.paths import SRC, out
import numpy as np, pandas as pd
import matplotlib.pyplot as plt, matplotlib.cm as cm
from matplotlib.colors import LinearSegmentedColormap, Normalize
import paperstyle as ps
from page_style import page_title                                # panel titles

ps.setup(); MM = ps.MM; S = str(SRC / 'lung'); OUT = str(out('Figure6', 'x').parent)
PROG = ['S100P', 'SLPI', 'LCN2', 'SPINK1', 'GDF15', 'CTSE', 'PSCA', 'AKR1B10', 'ANXA10', 'DUOXA2', 'NAPSA', 'CEACAM5', 'TFF3', 'TFF1', 'TFF2', 'MUC5B',
        'MUC5AC', 'AGR2', 'MUC1', 'KRT8', 'KRT16', 'CLDN4', 'MET', 'HSPA1B']
STRUCT = ['MYH11', 'TAGLN', 'ACTA2', 'CNN1', 'DES', 'LMOD1', 'PLN', 'TPM2', 'ACTG2', 'SPEG', 'SYNPO2', 'SORBS1', 'IGHA1', 'IGKC', 'MARCO']
P = pd.read_csv(f'{S}/n_niche_projection_pergene.csv'); P = P[(P.target == 'change (LUAD - source)') & P.patient.isin(['P1', 'P3', 'P10'])]
D = P.groupby('gene')[['learned', 'raw']].mean(); D['delta'] = D.learned - D.raw
D['set'] = np.where(D.index.isin(PROG), 'progression', np.where(D.index.isin(STRUCT), 'structure', ''))
D.sort_values('delta', ascending=False).to_csv(f'{OUT}/q_niche_proj_scatter.csv')
pct = lambda g: 100 * (D.loc[[x for x in g if x in D.index]].delta > 0).mean()
allp, pp, sp = 100 * (D.delta > 0).mean(), pct(PROG), pct(STRUCT)

LEARN, RAW = '#8A4A60', '#4E6378'
CM = LinearSegmentedColormap.from_list('lr', [RAW, '#A9B8C9', '#F3F3F6', '#D99AAE', LEARN]); V = 0.03
lo = float(np.percentile(np.r_[D.raw, D.learned], 1)) - 0.02; hi = float(np.percentile(np.r_[D.raw, D.learned], 99.5)) + 0.03
fig, ax = plt.subplots(figsize=(66 * MM, 60 * MM))
ax.fill_between([lo, hi], [lo, hi], [hi, hi], color=LEARN, alpha=0.05, lw=0, zorder=0)
ax.fill_between([lo, hi], [lo, lo], [lo, hi], color=RAW, alpha=0.05, lw=0, zorder=0)
ax.plot([lo, hi], [lo, hi], color=ps.PASTEL['neutral_dark'], lw=0.5, ls='--', zorder=1)
o = np.argsort(np.abs(D.delta.values))
ax.scatter(D.raw.values[o], D.learned.values[o], s=2.5, c=D.delta.values[o], cmap=CM, vmin=-V, vmax=V, lw=0, zorder=2, rasterized=True)
KEY = ['S100P', 'LCN2', 'CTSE', 'SPINK1']
POS = {'S100P': (0.115, 0.232), 'LCN2': (0.035, 0.198), 'CTSE': (0.205, 0.257), 'SPINK1': (0.010, 0.155), 'TFF3': (0.215, 0.305),
       'MYH11': (0.215, 0.070), 'DES': (0.175, 0.030)}
for g in KEY: ax.scatter([D.raw[g]], [D.learned[g]], s=14, facecolor='none', edgecolor='k', lw=0.5, zorder=4)
for g, (tx, ty) in POS.items():
    ax.annotate(g, xy=(D.raw[g], D.learned[g]), xytext=(tx, ty), color=LEARN if D.delta[g] > 0 else RAW, fontsize=ps.FS['annot'] + (0.5 if g in KEY else 0),
                fontweight='bold' if g in KEY else 'normal', fontstyle='italic', ha='center', va='center', zorder=5,
                arrowprops=dict(arrowstyle='-', color=ps.PASTEL['neutral_mid'], lw=0.4, shrinkA=1.5, shrinkB=1.5))
ax.text(0.03, 0.97, f'Above diagonal (learned better)\nProgression genes: {pp:.0f}%\nStructural genes: {sp:.0f}%',
        transform=ax.transAxes, va='top', ha='left', fontsize=ps.FS['annot'], linespacing=1.3)
ax.text(0.97, 0.09, 'Learned better', transform=ax.transAxes, ha='right', fontsize=ps.FS['annot'], color=LEARN)
ax.text(0.97, 0.03, 'Raw better', transform=ax.transAxes, ha='right', fontsize=ps.FS['annot'], color=RAW)
ax.set_xlim(lo, hi); ax.set_ylim(lo, hi); ax.set_aspect('equal')
ax.set_xlabel('kNN R² of change, raw niche mean'); ax.set_ylabel('kNN R² of change,\ntrained niche projection')
cb = fig.colorbar(cm.ScalarMappable(cmap=CM, norm=Normalize(-V, V)), ax=ax, fraction=0.045, pad=0.03, ticks=[-0.03, 0, 0.03])
cb.set_label('ΔR² (learned − raw)', fontsize=ps.FS['label']); cb.ax.tick_params(labelsize=ps.FS['tick'], width=0.6, length=2); cb.outline.set_linewidth(0.5)
page_title(fig, 'Learned niche embedding explanation')
ps.save(fig, f'{OUT}/fig6f_niche_embedding'); print(ps.check_fonts(f'{OUT}/fig6f_niche_embedding.svg'))
print(f'all {allp:.1f}%  progression {pp:.1f}%  structure {sp:.1f}%  n={len(D)}')
print(D.loc[list(POS)].round(3))
