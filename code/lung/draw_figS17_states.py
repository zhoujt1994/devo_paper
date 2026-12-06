"""Figure S17A: states of the AT2 spots of the two held-out patients (precursor, real paired LUAD and the prediction of each
method) on a joint UMAP of the 30-PC LUAD state space; E = energy distance to the real LUAD states.

Input   source_data/lung/{m_state_umap.npz, m_state_energy.csv}
Output  panels/FigureS17/figS17a_state_transition.{svg,pdf,png}
"""
import os, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))               # code/
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'aging'))     # paperstyle.py, page_style.py
from common.paths import SRC, out
import numpy as np, pandas as pd
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
import paperstyle as ps

ps.setup(); MM = ps.MM; S = str(SRC / 'lung'); OUT = str(out('FigureS17', 'x').parent); SUP = OUT
TR = {'P1': 'AAH→LUAD', 'P3': 'AIS→LUAD', 'P10': 'MIA→LUAD'}
TRN = {'AAH->LUAD': 'AAH→LUAD', 'AIS->LUAD': 'AIS→LUAD'}
MODELS = ['Linear sc', 'DEVO no-spatial', 'DEVO spatial']                       # baseline: Linear sc
SHORT = {'Copy source': 'Copy\nsource', 'Linear sc': 'Linear sc', 'LR': 'Linear\nregression', 'DEVO no-spatial': 'DEVO\nno spatial', 'DEVO spatial': 'DEVO\nspatial'}
MARK = {'P1': 'o', 'P3': 's', 'P10': '^'}
fp = lambda p: f'P = {p:.1g}' if p >= 1e-3 else f'P = {p:.0e}'.replace('e-0', 'e-')


def bars(ax, models, vals, width=0.62):
    for i, k in enumerate(models):
        ax.bar(i, np.mean(vals[k]), width, color=ps.METHOD[k][0], edgecolor=ps.METHOD[k][1], linewidth=0.6, zorder=1)
    ax.set_xticks(range(len(models))); ax.set_xticklabels([SHORT[k] for k in models]); ax.tick_params(axis='x', length=0)
    ax.set_xlim(-0.6, len(models) - 0.4)


def bracket(ax, x0, x1, y, txt):
    ax.plot([x0, x0, x1, x1], [y - 0.012, y, y, y - 0.012], color='k', lw=0.5, clip_on=False)
    ax.text((x0 + x1) / 2, y + 0.008, txt, ha='center', va='bottom', fontsize=ps.FS['annot'])


GP = ['P1', 'P3']

# ── state transition of AT2 spots, precursor -> LUAD; joint UMAP of the 30-PC LUAD state space per held-out patient ──
U = np.load(f'{S}/m_state_umap.npz'); E = pd.read_csv(f'{S}/m_state_energy.csv').set_index(['patient', 'set'])
SETS = [('Source', None), ('Real LUAD', None), ('DEVO spatial', 'DEVO spatial'), ('DEVO no-spatial', 'DEVO no-spatial'), ('Linear sc', 'Linear sc')]
REAL = '#E9C7CF'
fig, axs = plt.subplots(2, 5, figsize=(5 * 24 * MM, 2 * 24 * MM + 10 * MM), gridspec_kw=dict(wspace=0.08, hspace=0.42))
for r, p in enumerate(['P1', 'P3']):
    A = np.vstack([U[f'{p}|{s}'] for s, _ in SETS]); src_lab = TR[p].split('→')[0]
    for c, (s, mk) in enumerate(SETS):
        ax = axs[r, c]; V = U[f'{p}|{s}']
        ax.scatter(A[:, 0], A[:, 1], s=0.5, lw=0, color='#EDEDED', rasterized=True)
        if s != 'Real LUAD': ax.scatter(U[f'{p}|Real LUAD'][:, 0], U[f'{p}|Real LUAD'][:, 1], s=0.5, lw=0, color=REAL, rasterized=True)
        col = ps.METHOD[mk][1] if mk else (ps.PASTEL['neutral_dark'] if s == 'Source' else REAL)     # real LUAD in the same rose as the background layer
        ax.scatter(V[:, 0], V[:, 1], s=0.5, lw=0, color=col, rasterized=True)
        ax.set_xticks([]); ax.set_yticks([]); [q.set_visible(False) for q in ax.spines.values()]
        if r == 0: ax.set_title({'Source': 'Precursor\n(source)', 'Real LUAD': 'LUAD\n(real)', 'DEVO spatial': 'DEVO\nspatial',
                                 'DEVO no-spatial': 'DEVO\nno spatial', 'Linear sc': 'Linear sc'}[s], fontsize=ps.FS['label'], pad=2)
        if c == 0: ax.set_ylabel(f'{TR[p]}\n(AT2 spots)', fontsize=ps.FS['label'], labelpad=2)
        if s != 'Real LUAD': ax.text(0.5, -0.02, f"E = {E.loc[(p, s), 'energy']:.2f}", transform=ax.transAxes, fontsize=ps.FS['annot'], va='top', ha='center')
mk_ = lambda c: plt.Line2D([], [], ls='', marker='o', ms=3, mfc=c, mec='none')
LEG = [(ps.PASTEL['neutral_dark'], 'Precursor (source)'), (REAL, 'LUAD (real)'), (ps.METHOD['DEVO spatial'][1], 'DEVO spatial'),
       (ps.METHOD['DEVO no-spatial'][1], 'DEVO no spatial'), (ps.METHOD['Linear sc'][1], 'Linear sc')]
fig.legend([mk_(c) for c, _ in LEG], [t for _, t in LEG], loc='center left', bbox_to_anchor=(0.91, 0.5), handletextpad=0.1, labelspacing=0.6)
fig.text(0.5, 0.0, 'E, energy distance to the real LUAD states (30 PCs); lower is closer', fontsize=ps.FS['annot'], ha='center', va='top')
ps.save(fig, f'{OUT}/figS17a_state_transition')
