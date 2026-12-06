"""Figure S16: checks of the optimal-transport pairs between precursor and LUAD lesions.

The script draws one composite page with eight sub-panels (a to h). Figure S16 uses four of them:
  S16A = a  precursor and LUAD sections with sampled pairs (the composite shows the three held-out patients; the figure shows P1, P3)
  S16B = b  fraction of pairs with the same cell type, against the fraction expected under independence
  S16C = c  cosine similarity of paired spots of the same cell type, against random pairs of that cell type
  S16D = f  cell-type fractions of the paired target spots against those of the whole target sections
Sub-panels d (Mantel r), e (transition matrix), g (target reuse) and h (progression axis) are not placed in the figure.
Dense scatter layers are rasterised at 600 dpi; text and axes stay vector.

Input   source_data/lung/{supp_align_3d.npz, supp_align_preservation.csv, supp_align_coherence.csv, supp_align_mantel.csv,
        supp_align_composition.csv, supp_align_reuse.csv, supp_align_matrix.csv, supp_align_progression.csv}
Output  panels/FigureS16/figS16_composite.{svg,pdf,png}
"""
import os, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))               # code/
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'aging'))     # paperstyle.py, page_style.py
from common.paths import SRC, out
import numpy as np, pandas as pd
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec, GridSpecFromSubplotSpec
from mpl_toolkits.mplot3d import Axes3D  # noqa
import paperstyle as ps

ps.setup(); MM = ps.MM; S = str(SRC / 'lung'); OUT = str(out('FigureS16', 'x').parent); SUP = OUT
OTC, RNDC = ps.PASTEL['baseline_mid'], ps.PASTEL['neutral_light']          # OT pairs vs random / independence
MODELS = ['Linear sc', 'DEVO no-spatial', 'DEVO spatial']                       # baseline: Linear sc
SHORT = {'Linear sc': 'Linear sc', 'LR': 'Linear\nregression', 'DEVO no-spatial': 'Devo\nno spatial', 'DEVO spatial': 'Devo\nspatial'}
TR = {'P1': 'AAH→LUAD', 'P3': 'AIS→LUAD', 'P10': 'MIA→LUAD'}; MARK = {'P1': 'o', 'P3': 's', 'P10': '^'}
ctc = lambda c: ps.CELLTYPE.get(c, '#D8D8D8')


def letter(ax, s, x=-0.02, y=1.02):
    ax.text2D(x, y, s, transform=ax.transAxes, fontsize=ps.FS['letter'], fontweight='bold', va='bottom', ha='left') if hasattr(ax, 'text2D') else \
        ax.text(x, y, s, transform=ax.transAxes, fontsize=ps.FS['letter'], fontweight='bold', va='bottom', ha='right')


def paired_bars(ax, labels, a, b, la, lb, ylab, ylim=None, rot=0):
    x = np.arange(len(labels)); w = 0.38
    ax.bar(x - w / 2, a, w, color=OTC, label=la, zorder=2); ax.bar(x + w / 2, b, w, color=RNDC, label=lb, zorder=2)
    ax.set_xticks(x); ax.set_xticklabels(labels, rotation=rot, ha='right' if rot else 'center'); ax.tick_params(axis='x', length=0)
    ax.set_ylabel(ylab)
    if ylim: ax.set_ylim(*ylim)


def blank(ax):
    ax.set_xticks([]); ax.set_yticks([]); [s.set_visible(False) for s in ax.spines.values()]


# ════════════════════ checks of the lung pairs ════════════════════
Z = np.load(f'{S}/supp_align_3d.npz', allow_pickle=True); CTS = list(Z['celltypes'])
fig = plt.figure(figsize=(180 * MM, 230 * MM))
gs = GridSpec(7, 12, figure=fig, height_ratios=[0.8, 0.06, 0.85, 0.2, 1.25, 0.12, 0.8], hspace=0.5, wspace=2.2)
# a: 3D layers
present = set()
for j, (p, st) in enumerate([('P1', 'AAH'), ('P3', 'AIS'), ('P10', 'MIA')]):
    ax = fig.add_subplot(gs[0, 4 * j:4 * j + 4], projection='3d'); rng = np.random.RandomState(j)
    sxy, txy = Z[f'{p}|src_xy'], Z[f'{p}|tgt_xy']
    smn, srg = sxy.min(0), np.ptp(sxy, 0).max(); tmn, trg = txy.min(0), np.ptp(txy, 0).max()
    nz = lambda v, mn, rg: (v - mn) / rg
    for xy, cts, z, mn, rg in [(sxy, Z[f'{p}|src_ct'], 0, smn, srg), (txy, Z[f'{p}|tgt_ct'], 1, tmn, trg)]:
        ss = rng.choice(len(xy), min(2500, len(xy)), replace=False); q = nz(xy[ss], mn, rg); present |= {CTS[c] for c in cts[ss]}
        ax.scatter(q[:, 0], q[:, 1], z, s=0.8, c=[ctc(CTS[c]) for c in cts[ss]], lw=0, depthshade=False, rasterized=True)
    A, B = nz(Z[f'{p}|link_src'], smn, srg), nz(Z[f'{p}|link_tgt'], tmn, trg)
    for k in range(len(A)):
        ax.plot([A[k, 0], B[k, 0]], [A[k, 1], B[k, 1]], [0, 1], color=ctc(CTS[Z[f'{p}|link_ct'][k]]), lw=0.25, alpha=0.45, rasterized=True)
    ax.set_zlim(-0.05, 1.05); ax.set_box_aspect((1, 1, 0.8)); ax.view_init(elev=16, azim=-72)
    ax.set_xticks([]); ax.set_yticks([]); ax.set_zticks([0, 1]); ax.set_zticklabels([st, 'LUAD']); ax.tick_params(axis='z', pad=0)
    ax.grid(False)
    for pane in (ax.xaxis, ax.yaxis, ax.zaxis):
        pane.pane.set_facecolor('white'); pane.pane.set_alpha(0); pane.line.set_color((0, 0, 0, 0.15))
    ax.set_title(f'Held-out {p}: {st} → LUAD', fontsize=ps.FS['label'], pad=-2)
    if j == 0: letter(ax, 'a', -0.3, 0.98)
axl = fig.add_subplot(gs[1, :]); blank(axl)
order = [c for c in CTS if c in present]
axl.legend([plt.Line2D([], [], ls='', marker='o', ms=3.2, mfc=ctc(c), mec='none') for c in order], [ps.ctname(c) for c in order],
           loc='center', ncol=10, handletextpad=0.1, columnspacing=0.8, labelspacing=0.3, bbox_to_anchor=(0.5, 0.6))
# b: preservation
Pr = pd.read_csv(f'{S}/supp_align_preservation.csv'); ax = fig.add_subplot(gs[2, 0:4])
paired_bars(ax, Pr.transition, Pr.observed, Pr.independence, 'OT pairs', 'Independence', 'Same cell type\n(fraction of pairs)', (0, 0.65), rot=30)
ax.legend(loc='upper right', handlelength=0.8); ax.set_title('Cell type of paired spots', pad=3); letter(ax, 'b')
# c: coherence
Co = pd.read_csv(f'{S}/supp_align_coherence.csv'); ax = fig.add_subplot(gs[2, 4:9])
paired_bars(ax, [ps.ctname(c) for c in Co.celltype], Co.ot, Co.random, 'OT pairs', 'Random, same type', 'Source–target cosine', (0, 0.85), rot=40)
ax.legend(loc='upper left', handlelength=0.8, ncol=2, bbox_to_anchor=(0, 1.04)); ax.set_title('Expression similarity within cell type', pad=3); letter(ax, 'c')
# d: Mantel
Mn = pd.read_csv(f'{S}/supp_align_mantel.csv'); ax = fig.add_subplot(gs[2, 9:12])
paired_bars(ax, Mn.transition, Mn.ot, Mn.random, 'OT pairs', 'Shuffled targets', 'Mantel r', (-0.05, 0.6), rot=30)
ax.axhline(0, color=ps.PASTEL['neutral_mid'], lw=0.4); ax.legend(loc='upper right', handlelength=0.8)
ax.set_title('Expression distances', pad=3); letter(ax, 'd', -0.3)
# e: composition
Cm = pd.read_csv(f'{S}/supp_align_composition.csv'); ax = fig.add_subplot(gs[4, 8:12]); TRC = dict(zip(Pr.transition, ['#B7A48F', '#7884B4', '#D99AAE', '#9DB89A']))
for t, d in Cm.groupby('transition', sort=False):
    ax.scatter(d.true, d.paired, s=6, color=TRC[t], lw=0, label=t, zorder=2)
mx = Cm[['true', 'paired']].values.max() * 1.05; ax.plot([0, mx], [0, mx], ls=(0, (2, 1.5)), color=ps.PASTEL['neutral_mid'], lw=0.5, zorder=0)
ax.set_xlim(0, mx); ax.set_ylim(0, mx); ax.set_aspect('equal')
ax.text(0.04, 0.96, f'r = {np.corrcoef(Cm.true, Cm.paired)[0, 1]:.2f}', transform=ax.transAxes, va='top', fontsize=ps.FS['annot'])
ax.set_xlabel('Target section composition'); ax.set_ylabel('Paired-target composition'); ax.legend(loc='lower right', handletextpad=0.1, labelspacing=0.2)
ax.set_title('Cell-type composition', pad=3); letter(ax, 'f')
# f: target reuse
Ru = pd.read_csv(f'{S}/supp_align_reuse.csv'); ax = fig.add_subplot(gs[6, 0:2]); trs = list(Pr.transition)
for i, t in enumerate(trs):
    d = Ru[Ru.transition == t]; xj = i + np.random.RandomState(i).uniform(-0.15, 0.15, len(d))
    ax.scatter(xj[~d.heldout.values], d.distinct_targets[~d.heldout.values], s=7, color=OTC, lw=0, zorder=2)
    ax.scatter(xj[d.heldout.values], d.distinct_targets[d.heldout.values], s=10, facecolor='white', edgecolor=ps.PASTEL['baseline_dark'], lw=0.6, zorder=3)
ax.set_xticks(range(len(trs))); ax.set_xticklabels(trs, rotation=40, ha='right'); ax.tick_params(axis='x', length=0); ax.set_ylim(0, 1)
ax.set_ylabel('Distinct target spots\n(fraction of pairs)'); ax.set_title('Target reuse', pad=3); letter(ax, 'g', -0.5)
ax.legend([plt.Line2D([], [], ls='', marker='o', ms=2.6, mfc=OTC, mec='none'), plt.Line2D([], [], ls='', marker='o', ms=2.8, mfc='white', mec=ps.PASTEL['baseline_dark'], mew=0.6)],
          ['Training', 'Held out'], loc='lower left', handletextpad=0.1, labelspacing=0.2)
# g: transition matrix
Tm = pd.read_csv(f'{S}/supp_align_matrix.csv', index_col=0); ax = fig.add_subplot(gs[4, 0:7])
im = ax.imshow(Tm.values, cmap=ps.EXPR, vmin=0, vmax=1, aspect='auto')
lab = [ps.ctname(c) for c in Tm.index]; ax.set_xticks(range(len(lab))); ax.set_xticklabels(lab, rotation=60, ha='right'); ax.set_yticks(range(len(lab))); ax.set_yticklabels(lab)
ax.tick_params(length=0); ax.set_xlabel('Target cell type'); ax.set_ylabel('Source cell type'); [s.set_visible(False) for s in ax.spines.values()]
cb = fig.colorbar(im, ax=ax, fraction=0.04, pad=0.02, aspect=14); cb.set_label('P(target | source)'); cb.outline.set_linewidth(0.4)
ax.set_title('Cell-type transitions of the pairs', pad=3); letter(ax, 'e', -0.2)
# h: progression axis, source vs paired target score
Pg = pd.read_csv(f'{S}/supp_align_progression.csv').set_index('transition')
sub = GridSpecFromSubplotSpec(1, 4, subplot_spec=gs[6, 3:12], wspace=0.35)
lim = (-3.5, 6.5)
for j, (t, pts) in enumerate(zip(Z['prog_tr'], Z['prog_pts'])):
    ax = fig.add_subplot(sub[0, j]); ax.hexbin(pts[:, 0], pts[:, 1], gridsize=40, extent=lim * 2, cmap=ps.EXPR, mincnt=1, bins='log', lw=0, rasterized=True)
    ax.plot(lim, lim, ls=(0, (2, 1.5)), color=ps.PASTEL['neutral_mid'], lw=0.5); ax.set_xlim(lim); ax.set_ylim(lim); ax.set_aspect('equal')
    ax.text(0.04, 0.96, f"r = {Pg.loc[t, 'r_ot']:.2f}\nshuffled r = {Pg.loc[t, 'r_random']:.2f}", transform=ax.transAxes, va='top', fontsize=ps.FS['annot'])
    ax.set_title(f'{t}, progression axis' if j == 0 else t, pad=2); ax.set_xlabel('Source score (SD)')
    if j == 0: ax.set_ylabel('Paired-target score (SD)'); letter(ax, 'h', -0.62)
ps.save(fig, f'{SUP}/figS16_composite')

