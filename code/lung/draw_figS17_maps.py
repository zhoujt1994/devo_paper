"""Figure S17B and S17C: correlation between predicted and real LUAD maps for each differentially expressed gene (DEG) of a
held-out transition. One point per DEG; x = comparison method (Linear sc, Devo no spatial), y = Devo spatial; smoothed map r
against the real LUAD map. Counts = genes above the diagonal / all DEGs; P = two-sided Wilcoxon signed-rank test over genes.

  B  held-out AIS patient (P3)      C  held-out AAH patient (P1)

Input   source_data/lung/lung_maps_transitions_pergene.csv
Output  panels/FigureS17/{figS17b_maps_P3_AIS, figS17c_maps_P1_AAH}.{svg,pdf,png}; the tests are written to
        panels/FigureS17/lung_maps_transitions_tests.csv (a copy is in source_data/lung/)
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

ps.setup(); MM = ps.MM; S = str(SRC / 'lung'); OUT = str(out('FigureS17', 'x').parent)
D0 = pd.read_csv(f'{S}/lung_maps_transitions_pergene.csv')
BASE = [('Linear sc', 'Linear sc'), ('DEVO no-spatial', 'Devo no spatial')]
def ptxt(p):
    if p >= 1e-3: return f'P = {p:.2g}'
    return f'P = {p:.1e}'.replace('e-0', 'e-')
tests = []
for t, pt in [('AAH->LUAD', 'P1'), ('AIS->LUAD', 'P3')]:
    D = D0[D0.transition == t].set_index('gene')[['DEVO spatial'] + [b for b, _ in BASE]].dropna()
    lo, hi = float(D.min().min()), float(D.max().max()); pad = 0.05 * (hi - lo); lo, hi = lo - pad, hi + pad
    fig, axs = plt.subplots(1, 2, figsize=(92 * MM, 46 * MM), gridspec_kw=dict(wspace=0.5))
    for ax, (b, bl) in zip(axs, BASE):
        d = D['DEVO spatial'] - D[b]; w = int((d > 0).sum()); p = wilcoxon(d).pvalue
        tests.append(dict(transition=t, patient=pt, comparison=f'Devo spatial vs {bl}', n_genes=len(d), mean_spatial=D['DEVO spatial'].mean(),
                          mean_base=D[b].mean(), genes_spatial_better=w, p_wilcoxon=p))
        ax.plot([lo, hi], [lo, hi], color=ps.PASTEL['neutral_mid'], lw=0.5, ls='--', zorder=1)
        ax.scatter(D[b], D['DEVO spatial'], s=2.5, facecolor=ps.METHOD['DEVO spatial'][0], edgecolor=ps.METHOD['DEVO spatial'][1], lw=0.2, zorder=2, rasterized=True)
        ax.set_xlim(lo, hi); ax.set_ylim(lo, hi); ax.set_aspect('equal')
        ax.set_xlabel(f'Map r, {bl}'); ax.set_ylabel('Map r, Devo spatial')
        ax.text(0.03, 0.97, f'{w}/{len(d)} genes above\n{ptxt(p)}', transform=ax.transAxes, va='top', ha='left', fontsize=ps.FS['annot'])
    fig.suptitle(f"Lung maps, {t.replace('->', '→')} ({pt})", fontsize=ps.FS['label'], y=0.95)
    key = f"{OUT}/figS17{'b' if pt == 'P3' else 'c'}_maps_{pt}_{t.split('->')[0]}"; ps.save(fig, key); print(key, ps.check_fonts(f'{key}.svg'))
T = pd.DataFrame(tests); T.to_csv(f'{OUT}/lung_maps_transitions_tests.csv', index=False)
pd.set_option('display.width', 250); print(T.round(4).to_string(index=False))
