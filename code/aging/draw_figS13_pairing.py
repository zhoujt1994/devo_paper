"""Figure S13B to S13D: comparison of three rules for pairing cells between consecutive sections (nearest cell, balanced
optimal transport within cell type, random).

  B  pairs of 300 astrocytes between the sections at 6.6 and 15.8 months, drawn on the target section
  C  section delta-PCC over the 50 age genes for Devo no spatial and Devo spatial trained on the pairs of each rule (13 rollouts);
     brackets give the number of rollouts won and the two-sided Wilcoxon signed-rank P, computed here
  D  Pearson r over genes between the mean change of the paired cells and the real mean change, per training transition x group
     (the left axes of the output file; the right axes, size of the paired change, are not placed in the figure)

Input   source_data/aging/{meta.json, supp_matching_links.npz, supp_matching_locality.csv, supp_matching_fidelity.csv,
        supp_matching_benchmark.csv}
Output  panels/FigureS13/{figS13b_links, figS13c_benchmark, figS13d_fidelity}.{svg,pdf,png}
"""
import os, sys, json
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))               # code/
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'aging'))     # paperstyle.py, page_style.py
from common.paths import SRC, out
import numpy as np, pandas as pd
import matplotlib.pyplot as plt
import paperstyle as ps

ps.setup(); MM = ps.MM; S = str(SRC / 'aging'); OUT = str(out('FigureS13', 'x').parent)
MODELS = ['Linear sc', 'DEVO no-spatial', 'DEVO spatial']                       # baseline: Linear sc
SHORT = {'Linear sc': 'Linear sc', 'LR': 'Linear\nregression', 'DEVO no-spatial': 'DEVO\nno spatial', 'DEVO spatial': 'DEVO\nspatial'}
META = json.load(open(f'{S}/meta.json')); HELD = set(META['held']); AGE = META['ages']
fp = lambda p: f'P = {p:.1g}' if p >= 1e-3 else (f'P = {p:.0e}'.replace('e-0', 'e-') if p >= 1e-300 else 'P < 1e-300')
nn_ = lambda s: s.replace(' in ', ', ').replace('_', ' ')                     # 'Astrocyte in CC/ACO' -> 'Astrocyte, CC/ACO'


def bracket(ax, x0, x1, y, txt, h=0.012):
    ax.plot([x0, x0, x1, x1], [y - h, y, y, y - h], color='k', lw=0.5, clip_on=False)
    ax.text((x0 + x1) / 2, y + h * 0.6, txt, ha='center', va='bottom', fontsize=ps.FS['annot'])


SUP = OUT

PK = ['fwd', 'ot50', 'rand']
PLAB = {'fwd': 'Nearest\ncell', 'ot50': 'Balanced\nOT', 'rand': 'Random'}
PCOL = {'fwd': ('#C9D8C6', '#5E7A5B'), 'ot50': ps.METHOD['DEVO spatial'], 'rand': (ps.PASTEL['neutral_light'], ps.PASTEL['neutral_dark'])}
Lk = np.load(f'{S}/supp_matching_links.npz'); Lc = pd.read_csv(f'{S}/supp_matching_locality.csv'); Fc = pd.read_csv(f'{S}/supp_matching_fidelity.csv')
Bc = pd.read_csv(f'{S}/supp_matching_benchmark.csv', dtype={'start': str, 'target': str})
# B: pair links for 300 astrocytes, 6.6 -> 15.8 months (registered source position -> paired target cell), on the target section
bg = Lk['bg']; c0 = bg.mean(0)
fig, axs = plt.subplots(1, 3, figsize=(120 * MM, 34 * MM), gridspec_kw=dict(wspace=0.04))
for ax, k in zip(axs, PK):
    ax.scatter(bg[:, 0] - c0[0], -(bg[:, 1] - c0[1]), s=0.15, lw=0, color=ps.PASTEL['neutral_light'], rasterized=True)
    a, b = Lk[f'{k}_src'] - c0, Lk[f'{k}_tgt'] - c0
    for (x0, y0), (x1, y1) in zip(a, b): ax.plot([x0, x1], [-y0, -y1], color=PCOL[k][1], lw=0.25, alpha=0.6, rasterized=True)
    ax.scatter(a[:, 0], -a[:, 1], s=0.8, lw=0, color='k', rasterized=True)
    med = Lc[Lc.pairing == k].median_dist_um.median()
    ax.set_title(f"{PLAB[k].replace(chr(10), ' ')}\nmedian pair distance {med:,.0f} µm", fontsize=ps.FS['tick'], pad=2)
    ax.set_aspect('equal'); ax.set_xticks([]); ax.set_yticks([]); [q.set_visible(False) for q in ax.spines.values()]
ax.plot([2600, 3600], [-3300, -3300], color='k', lw=0.8); ax.text(3100, -3450, '1 mm', ha='center', va='top', fontsize=ps.FS['annot'])
ps.save(fig, f'{SUP}/figS13b_links')
# D: fidelity of the mean change that the pairs carry, per transition x source group
fig, axs = plt.subplots(1, 2, figsize=(104 * MM, 40 * MM), gridspec_kw=dict(wspace=0.45))
ps.violins(axs[0], PK, {k: Fc[Fc.pairing == k].r for k in PK}, PLAB, colors=PCOL); axs[0].set_ylabel('Paired vs real\nmean change (r)'); axs[0].set_ylim(-0.2, 1.0)
ps.violins(axs[1], PK, {k: np.log2(Fc[Fc.pairing == k].size_ratio) for k in PK}, PLAB, colors=PCOL)
axs[1].axhline(0, color=ps.PASTEL['neutral_mid'], lw=0.5, ls=(0, (2, 1.5))); axs[1].set_ylabel('Size of paired change\n/ real change (log2)')
ps.save(fig, f'{SUP}/figS13d_fidelity')
# C: rollout benchmark (age genes), Devo no spatial and Devo spatial per pairing rule, and linear regression
W = Bc.pivot_table(index=['start', 'target'], columns='arm', values='age')
keys = ['lr'] + [f'{m}_{k}' for k in PK for m in ('nosp', 'sp')]; pos = [0, 1.3, 2.1, 3.4, 4.2, 5.5, 6.3]
COLS = {'lr': ps.METHOD['LR'], **{f'nosp_{k}': (ps.PASTEL['ours_tiny'], PCOL[k][1]) for k in PK}, **{f'sp_{k}': PCOL[k] for k in PK}}
LABS = {'lr': 'LR', **{f'nosp_{k}': 'no\nsp.' for k in PK}, **{f'sp_{k}': 'sp.' for k in PK}}
fig, ax = plt.subplots(figsize=(84 * MM, 44 * MM)); ps.violins(ax, keys, {k: W[k] for k in keys}, LABS, colors=COLS, positions=pos, width=0.62)
ax.set_xticks([0, 1.7, 3.8, 5.9]); ax.set_xticklabels(['Linear\nregression'] + [PLAB[k] for k in PK])
hd = [plt.Rectangle((0, 0), 1, 1, fc=ps.PASTEL['ours_tiny'], ec=ps.PASTEL['neutral_dark'], lw=0.6), plt.Rectangle((0, 0), 1, 1, fc=ps.PASTEL['neutral_mid'], ec=ps.PASTEL['neutral_dark'], lw=0.6)]
ax.legend(hd, ['DEVO, no spatial input (left, light)', 'DEVO, spatial input (right)'], loc='upper left', bbox_to_anchor=(1.0, 0.6), handlelength=1.0)
from scipy.stats import wilcoxon as _w
for x0, x1, k in [(1.3, 2.1, 'fwd'), (3.4, 4.2, 'ot50'), (5.5, 6.3, 'rand')]:
    d = W[f'sp_{k}'] - W[f'nosp_{k}']; bracket(ax, x0, x1, 0.80, f"{int((d > 0).sum())}/{len(d)}, {fp(_w(d).pvalue)}", h=0.015)
d = W['sp_ot50'] - W['sp_fwd']; bracket(ax, 2.1, 4.2, 0.88, f"{int((d > 0).sum())}/{len(d)}, {fp(_w(d).pvalue)}", h=0.015)
d = W['sp_ot50'] - W['sp_rand']; bracket(ax, 4.2, 6.3, 0.96, f"{int((d > 0).sum())}/{len(d)}, {fp(_w(d).pvalue)}", h=0.015)
ax.set_ylim(0.2, 0.9); ax.set_yticks([0.2, 0.4, 0.6, 0.8]); ax.set_ylabel('Section Δ-PCC\n(50 age genes)')
ps.save(fig, f'{SUP}/figS13c_benchmark')
for f in sorted(os.listdir(SUP)):
    if f.startswith('figS13') and f.endswith('.svg'): print(f, 'fonts (pt):', ps.check_fonts(f'{SUP}/{f}'))

