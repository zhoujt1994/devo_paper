"""Figure 5B to 5F: accuracy of predicted brain aging and maps of C4b.

  B, C  section delta-PCC per rollout (13 rollouts), over all 300 genes and over the 50 age genes
  D     section delta-PCC over the 50 age genes per rollout x (cell type x region) group
  E     along-trajectory correlation per group of the two long rollouts, median over the 50 age genes
  F     maps of C4b along the batch-B rollout from the held-out mouse 57: real sections and Devo spatial

Stars on the brackets come from the two-sided Wilcoxon signed-rank P values in ab_tests.csv and ef_tests.csv.
Scatter layers with thousands of points are rasterised (600 dpi); text and axes stay vector.

Input   source_data/aging/{meta.json, a_rollout_dpcc.csv, ab_tests.csv, b_group_dpcc.csv, c_maps_long.npz, c_spatial_r.csv,
        e_traj_group_median_r.csv, e_trend_group_median_r.csv, ef_tests.csv}
Output  panels/Figure5/{fig5bc_rollout_dpcc, fig5d_group_dpcc, fig5e_trajectory_pcc, fig5f_maps_C4b}.{svg,pdf,png}
"""
import os, sys, json
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))               # code/
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'aging'))     # paperstyle.py, page_style.py
from common.paths import SRC, out
import numpy as np, pandas as pd
import matplotlib.pyplot as plt
import paperstyle as ps
from page_style import stars, page_title                         # stars and panel titles

ps.setup(); MM = ps.MM; S = str(SRC / 'aging'); OUT = str(out('Figure5', 'x').parent)
MODELS = ['Linear sc', 'DEVO no-spatial', 'DEVO spatial']                       # baseline: Linear sc
SHORT = {'Linear sc': 'Linear sc', 'LR': 'Linear\nregression', 'DEVO no-spatial': 'Devo\nno spatial', 'DEVO spatial': 'Devo\nspatial'}
META = json.load(open(f'{S}/meta.json')); HELD = set(META['held']); AGE = META['ages']
fp = lambda p: f'P = {p:.1g}' if p >= 1e-3 else (f'P = {p:.0e}'.replace('e-0', 'e-') if p >= 1e-300 else 'P < 1e-300')
nn_ = lambda s: s.replace(' in ', ', ').replace('_', ' ')                     # 'Astrocyte in CC/ACO' -> 'Astrocyte, CC/ACO'


def bracket(ax, x0, x1, y, txt, h=0.012):
    ax.plot([x0, x0, x1, x1], [y - h, y, y, y - h], color='k', lw=0.5, clip_on=False)
    ax.text((x0 + x1) / 2, y + h * 0.6, txt, ha='center', va='bottom', fontsize=ps.FS['annot'])


# ── B, C: section-level Δ-PCC per rollout (13 rollouts), all genes and the 50 age genes ──
R = pd.read_csv(f'{S}/a_rollout_dpcc.csv', dtype={'start': str, 'target': str}); T = pd.read_csv(f'{S}/ab_tests.csv')
fig, axs = plt.subplots(1, 2, figsize=(100 * MM, 44 * MM), sharey=True, gridspec_kw=dict(wspace=0.15))
for ax, g, title in zip(axs, ['all', 'age'], ['All 300 genes', '50 age genes']):
    W = R.pivot_table(index=['start', 'target'], columns='model', values=g)[MODELS]; ps.violins(ax, MODELS, {k: W[k] for k in MODELS}, SHORT)
    tt = T[(T.level == 'rollout') & (T.genes == g)].set_index('b')
    bracket(ax, 1, 2, 0.90, stars(tt.loc['DEVO no-spatial', 'p']))
    bracket(ax, 0, 2, 1.01, stars(tt.loc['Linear sc', 'p']))
    ax.set_title(title, fontsize=ps.FS['label'], pad=12)
axs[0].set_ylim(0, 1.0); axs[0].set_yticks([0, 0.25, 0.5, 0.75, 1.0]); axs[0].set_ylabel('Section Δ-PCC')
ps.save(fig, f'{OUT}/fig5bc_rollout_dpcc')

# ── D: section Δ-PCC on the age genes per (rollout, cell type x region group): Devo spatial against each baseline ──
A = pd.read_csv(f'{S}/b_group_dpcc.csv', dtype={'start': str, 'target': str})
W = A.pivot_table(index=['start', 'target', 'niche'], columns='model', values='age').dropna()
fig, ax = plt.subplots(figsize=(50 * MM, 46 * MM)); ps.violins(ax, MODELS, {k: W[k] for k in MODELS}, SHORT)
tt = T[(T.level == 'group') & (T.genes == 'age')].set_index('b')
bracket(ax, 1, 2, 1.04, stars(tt.loc['DEVO no-spatial', 'p']), h=0.02)
bracket(ax, 0, 2, 1.17, stars(tt.loc['Linear sc', 'p']), h=0.02)
ax.axhline(0, color=ps.PASTEL['neutral_mid'], lw=0.4); ax.set_ylim(-0.6, 1.1); ax.set_yticks([-0.5, 0, 0.5, 1.0])
ax.set_ylabel('Section Δ-PCC per group\n(50 age genes)')
page_title(fig, 'Accuracy across groups')
ps.save(fig, f'{OUT}/fig5d_group_dpcc')

# ── F: maps of an age gene along a long rollout, real against prediction (with traj=True also the section mean over age) ──
# spatial r: prediction against the real section on a 200 um grid in the frame of the start section
ZM = np.load(f'{S}/c_maps_long.npz', allow_pickle=True); DGc = list(ZM['genes'])
RS = pd.read_csv(f'{S}/c_spatial_r.csv', dtype={'start': str, 'mouse': str}).set_index(['start', 'mouse', 'model', 'gene']).r
LONGc = {'7': ['11', '14', '19', '30', '33', '38', '42', '46'], '57': ['61', '70', '75', '80', '86', '93']}
key = lambda k: k.replace(' ', '_')
ROWLAB = {'real': 'Real', 'DEVO spatial': 'Devo\nspatial', 'DEVO no-spatial': 'Devo\nno spatial', 'LR': 'Linear\nregression', 'Linear sc': 'Linear sc'}

def age_maps(start, show, rows, genes, path, traj=True, w=17, title=None):
    xy0 = ZM[f'{start}__xy']; c0 = xy0.mean(0); lim = np.percentile(xy0 - c0, [0.5, 99.5], axis=0); ar = (lim[1, 1] - lim[0, 1]) / (lim[1, 0] - lim[0, 0])
    cols = [start] + show; nr = len(genes) * len(rows)
    wr = [1] * len(cols) + ([0.62, 1.9] if traj else [])
    fig = plt.figure(figsize=(sum(wr) * w * MM + 14 * MM, nr * w * ar * MM + 12 * MM))
    gs = fig.add_gridspec(nr, len(wr), width_ratios=wr, wspace=0.04, hspace=0.2)
    for gi_, g in enumerate(genes):
        j = DGc.index(g); allv = np.concatenate([ZM[f'{start}__start'][:, j]] + [ZM[f'{start}__{m}__real'][:, j] for m in LONGc[start]])
        lo, hi = np.percentile(allv, [1, 99])
        for ri, row in enumerate(rows):
            r = gi_ * len(rows) + ri
            for ci, m in enumerate(cols):
                ax = fig.add_subplot(gs[r, ci]); ax.set_xticks([]); ax.set_yticks([]); [q.set_visible(False) for q in ax.spines.values()]
                if ci == 0:
                    xy, v = (xy0, ZM[f'{start}__start'][:, j]) if ri == 0 else (None, None)
                elif row == 'real':
                    xy, v = ZM[f'{start}__{m}__real_xy'], ZM[f'{start}__{m}__real'][:, j]
                else:
                    xy, v = xy0, ZM[f'{start}__{m}__{key(row)}'][:, j]
                if xy is not None:
                    o = np.argsort(v); sc = ax.scatter(xy[o, 0] - c0[0], -(xy[o, 1] - c0[1]), c=v[o], s=0.2, lw=0, cmap=ps.EXPR, vmin=lo, vmax=hi, rasterized=True)
                ax.set_xlim(lim[0, 0], lim[1, 0]); ax.set_ylim(-lim[1, 1], -lim[0, 1]); ax.set_aspect('equal')
                if r == 0: ax.set_title(f"{AGE[m]:g} mo" + (' (start)' if ci == 0 else ' *' if m in HELD else ''), fontsize=ps.FS['tick'], pad=2)
                if ci == 0: ax.set_ylabel(ROWLAB[row], fontsize=ps.FS['tick'], rotation=0, ha='right', va='center', labelpad=2)
                if ci > 0 and row != 'real':
                    ax.text(0.5, -0.02, f"r = {RS[(start, m, row, g)]:.2f}", transform=ax.transAxes, fontsize=ps.FS['annot'], ha='center', va='top')
            if ri == 0:
                ax0 = fig.axes[-len(cols)]; ax0.text(-0.75, 0.5 - (len(rows) - 1) * 0.55, g, transform=ax0.transAxes, rotation=90, ha='center', va='center', style='italic', fontsize=ps.FS['label'])
        if traj:                                                                   # section-mean trajectory of this gene over all the rollout's ages
            ax = fig.add_subplot(gs[gi_ * len(rows):(gi_ + 1) * len(rows), -1]); path_ = LONGc[start]; ages = [AGE[start]] + [AGE[m] for m in path_]
            real = [ZM[f'{start}__start'][:, j].mean()] + [ZM[f'{start}__{m}__real'][:, j].mean() for m in path_]
            for i_, k in enumerate(MODELS):
                pr = [real[0]] + [ZM[f'{start}__{m}__{key(k)}'][:, j].mean() for m in path_]
                ax.plot(ages, pr, color=ps.METHOD[k][1], lw=0.9)
                ax.text(0.03, 0.97 - i_ * 0.1, f"error {np.mean(np.abs(np.array(pr[1:]) - np.array(real[1:]))):.2f}", transform=ax.transAxes, fontsize=ps.FS['annot'], color=ps.METHOD[k][1], va='top')   # mean |pred - real| over the predicted ages
            ax.plot(ages, real, color='k', lw=0.5, ls=':')
            ax.scatter(ages[1:], real[1:], s=7, facecolor=['k' if m in HELD else 'white' for m in path_], edgecolor='k', lw=0.5, zorder=4)
            ax.scatter(ages[:1], real[:1], s=10, marker='D', color='k', zorder=4)
            ax.set_ylabel('Section mean', fontsize=ps.FS['tick']); ax.set_xticks([0, 10, 20, 30]); ax.set_xlim(2, 35)
            if gi_ == len(genes) - 1: ax.set_xlabel('Age (months)')
            lo_, hi_ = ax.get_ylim(); ax.set_ylim(lo_, hi_ + (hi_ - lo_) * 0.35)
    if traj:
        hd = [plt.Line2D([], [], color=ps.METHOD[k][1], lw=0.9) for k in MODELS] + [plt.Line2D([], [], ls=':', color='k', lw=0.5, marker='o', ms=2.5, mfc='white', mec='k', mew=0.5)]
        fig.legend(hd, [ps.LABEL[k] for k in MODELS] + ['Real'], loc='lower center', bbox_to_anchor=(0.5, -0.12), ncol=4, handlelength=1.4, columnspacing=1.0)
    if title: page_title(fig, title)
    ps.save(fig, path)

# C4b along the batch-B rollout from the held-out mouse 57, rows Real and Devo spatial; columns 18.8, 19.8*, 24.6*, 28.5 months
# (* = held-out mouse)
SHOW = ['75', '80', '86', '93']
age_maps('57', SHOW, ['real', 'DEVO spatial'], ['C4b'], f'{OUT}/fig5f_maps_C4b', traj=False, title='Spatial expression: C4b')

# ── E: along-trajectory gene PCC per (rollout, group): median over the 50 age genes ──
E = pd.read_csv(f'{S}/e_traj_group_median_r.csv', dtype={'start': str}); Et = pd.read_csv(f'{S}/e_trend_group_median_r.csv', dtype={'start': str})
T2 = pd.read_csv(f'{S}/ef_tests.csv')
# the trend version leaves Linear sc out: its prediction is a straight line in age, so its r with the real linear trend is 1 by construction
for Df, met, title, path, MM_ in [(E, 'traj_r', None, f'{OUT}/fig5e_trajectory_pcc', MODELS)]:
    fig, ax = plt.subplots(figsize=(50 * MM if len(MM_) == 3 else 38 * MM, 46 * MM))
    ps.violins(ax, MM_, {k: Df[k] for k in MM_}, SHORT); o_ = len(MM_) - 3
    tt = T2[T2.metric == f'{met} (group median over genes)'].set_index('b')
    bracket(ax, 1 + o_, 2 + o_, 0.92, stars(tt.loc['DEVO no-spatial', 'p']), h=0.02)
    if 'Linear sc' in MM_: bracket(ax, 0, 2, 1.06, stars(tt.loc['Linear sc', 'p']), h=0.02)
    if title: ax.set_title(title, fontsize=ps.FS['label'], pad=13)
    ax.axhline(0, color=ps.PASTEL['neutral_mid'], lw=0.4)
    ax.set_ylim(-0.4, 1.0); ax.set_yticks([-0.25, 0, 0.25, 0.5, 0.75, 1.0]); ax.set_ylabel('Along-trajectory PCC\n(median over age genes)')
    page_title(fig, 'Age-trajectory fidelity')
    ps.save(fig, path)

for f in sorted(os.listdir(OUT)):
    if f.endswith('.svg'): print(f, 'fonts (pt):', ps.check_fonts(f'{OUT}/{f}'))
