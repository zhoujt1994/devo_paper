"""Figure S14A and S14D: per-gene comparison of Devo spatial with Linear sc and with Devo no spatial.

One point per gene; x = comparison method, y = Devo spatial; a point above the diagonal means that Devo spatial is closer to the
real data. Counts = genes above the diagonal / all genes; P = two-sided Wilcoxon signed-rank test over genes (paired).
  A  aging trajectories: the 50 age genes; Pearson r of the predicted against the real expression trajectory over age within each
     cell type x region group, mean over the groups and the two long rollouts (e_traj_gene_r.csv)
  D  aging maps: the 16 mapped age genes; Pearson r of the predicted against the real map on a 200 um grid, mean over every
     rollout step and both rollouts (c_spatial_r.csv)

Input   source_data/aging/{c_spatial_r.csv, e_traj_gene_r.csv}
Output  panels/FigureS14/{figS14a_trajectories, figS14d_maps}.{svg,pdf,png}; the per-gene values and the tests are written to
        panels/FigureS14/gene_general_pergene.csv and gene_general_tests.csv (copies of both are in source_data/aging/)
"""
import os, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))               # code/
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'aging'))     # paperstyle.py, page_style.py
from common.paths import SRC, out
import numpy as np, pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import wilcoxon
import paperstyle as ps

ps.setup(); MM = ps.MM; S = str(SRC / 'aging'); OUT = str(out('FigureS14', 'x').parent)
C = pd.read_csv(f'{S}/c_spatial_r.csv', dtype={'start': str}).pivot_table(index=['start', 'mouse', 'gene'], columns='model', values='r')
E = pd.read_csv(f'{S}/e_traj_gene_r.csv', dtype={'start': str}).pivot_table(index=['start', 'niche', 'gene'], columns='model', values='r')
SETS = {'figS14d_maps': ('Aging maps, 16 age genes', 'Map r', C.groupby(level='gene').mean()),
        'figS14a_trajectories': ('Aging trajectories (behind Fig. 5F, 5G)', 'Trajectory r', E.groupby(level='gene').mean())}
BASE = [('Linear sc', 'Linear sc'), ('DEVO no-spatial', 'Devo no spatial')]
per, tests = [], []
def ptxt(p):
    if p >= 1e-3: return f'P = {p:.2g}'
    return f'P = {p:.1e}'.replace('e-0', 'e-')                       # P format of the lung panels
for key, (title, lab, D) in SETS.items():
    D = D[['DEVO spatial'] + [b for b, _ in BASE]].dropna()
    per.append(D.reset_index().assign(panel=key))
    lo, hi = float(D.min().min()), float(D.max().max()); pad = 0.05 * (hi - lo); lo, hi = lo - pad, hi + pad
    fig, axs = plt.subplots(1, 2, figsize=(92 * MM, 46 * MM), gridspec_kw=dict(wspace=0.5))
    for ax, (b, bl) in zip(axs, BASE):
        d = D['DEVO spatial'] - D[b]; w = int((d > 0).sum()); p = wilcoxon(d).pvalue
        tests.append(dict(panel=key, comparison=f'Devo spatial vs {bl}', n_genes=len(d), mean_spatial=D['DEVO spatial'].mean(), mean_base=D[b].mean(),
                          genes_spatial_better=w, p_wilcoxon=p))
        ax.plot([lo, hi], [lo, hi], color=ps.PASTEL['neutral_mid'], lw=0.5, ls='--', zorder=1)
        s = 9 if len(d) < 60 else 2.5
        ax.scatter(D[b], D['DEVO spatial'], s=s, facecolor=ps.METHOD['DEVO spatial'][0], edgecolor=ps.METHOD['DEVO spatial'][1],
                   lw=0.4 if len(d) < 60 else 0.2, zorder=2, rasterized=len(d) > 60)
        ax.set_xlim(lo, hi); ax.set_ylim(lo, hi); ax.set_aspect('equal')
        ax.set_xlabel(f'{lab}, {bl}'); ax.set_ylabel(f'{lab}, Devo spatial')
        ax.text(0.03, 0.97, f'{w}/{len(d)} genes above\n{ptxt(p)}', transform=ax.transAxes, va='top', ha='left', fontsize=ps.FS['annot'])
    fig.suptitle(title, fontsize=ps.FS['label'], y=0.95)
    ps.save(fig, f'{OUT}/{key}'); ps.check_fonts(f'{OUT}/{key}.svg')
pd.concat(per).to_csv(f'{OUT}/gene_general_pergene.csv', index=False)
T = pd.DataFrame(tests); T.to_csv(f'{OUT}/gene_general_tests.csv', index=False)
pd.set_option('display.width', 250); print(T.round(4).to_string(index=False))
