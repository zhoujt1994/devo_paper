"""Figure S13A (and further checks of the aging pairs): registration and optimal-transport pairing of consecutive sections.

The script draws one composite page with eight sub-panels (a to h). Figure S13A is sub-panel a: source and target sections of three
training transitions with 300 optimal-transport pairs drawn as lines. Sub-panels b to h are not placed in the figure; c, e and f
show the same data as Figure S13B, D and C, which are drawn one by one by draw_figS13_pairing.py.
Dense scatter and link layers are rasterised at 600 dpi; text and axes stay vector.

Input   source_data/aging/{meta.json, supp_align_links.npz, supp_align_registration.csv, supp_align_mantel.csv,
        supp_align_coherence.csv, supp_matching_links.npz, supp_matching_locality.csv, supp_matching_fidelity.csv,
        supp_matching_benchmark.csv}
Output  panels/FigureS13/figS13_composite.{svg,pdf,png}
"""
import os, sys, json
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))               # code/
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'aging'))     # paperstyle.py, page_style.py
from common.paths import SRC, out
import numpy as np, pandas as pd
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpecFromSubplotSpec as SubGS
from mpl_toolkits.mplot3d.art3d import Line3DCollection
from scipy.stats import wilcoxon
import paperstyle as ps

ps.setup(); MM = ps.MM; S = str(SRC / 'aging'); OUT = str(out('FigureS13', 'x').parent); SUP = OUT
MODELS = ['Linear sc', 'DEVO no-spatial', 'DEVO spatial']                       # baseline: Linear sc
SHORT = {'Linear sc': 'Linear sc', 'LR': 'Linear\nregression', 'DEVO no-spatial': 'Devo\nno spatial', 'DEVO spatial': 'Devo\nspatial'}
META = json.load(open(f'{S}/meta.json')); HELD = set(META['held']); AGE = META['ages']
fp = lambda p: f'P = {p:.1g}' if p >= 1e-3 else f'P = {p:.0e}'.replace('e-0', 'e-')
# colours of the cell types of the aging atlas (the palette of paperstyle holds the lung cell types)
CT = {'Neuron-Excitatory': '#8FA3BF', 'Neuron-Inhibitory': '#C9B37E', 'Neuron-MSN': '#D4B5C8', 'Oligodendrocyte': '#9DB89A',
      'Astrocyte': '#D9A6A0', 'Endothelial': '#6F9A9A', 'Microglia': '#B48FA8', 'OPC': '#E0C49A', 'Pericyte': '#9EB6D3',
      'VLMC': '#B7A48F', 'VSMC': '#A99BC4', 'Ependymal': '#C98E8E', 'Macrophage': '#8C9C7A', 'Neuroblast': '#C2B26A',
      'NSC': '#8DB3A5', 'Neutrophil': '#9A8070', 'T cell': '#7E8FA6', 'B cell': '#D8B48C'}
CTN = {'Neuron-Excitatory': 'Excitatory neuron', 'Neuron-Inhibitory': 'Inhibitory neuron', 'Neuron-MSN': 'Medium spiny neuron',
       'NSC': 'Neural stem cell'}
ctn = lambda c: CTN.get(c, c)
grp = lambda s: (lambda c, r: f'{ctn(c)}, {r.replace("_", " ")}')(*s.split(' in '))


def bracket(ax, x0, x1, y, txt, h=0.012):
    ax.plot([x0, x0, x1, x1], [y - h, y, y, y - h], color='k', lw=0.5, clip_on=False)
    ax.text((x0 + x1) / 2, y + h * 0.6, txt, ha='center', va='bottom', fontsize=ps.FS['annot'])


def letter(fig, ax, s, dx=-6, dy=2):
    bb = ax.get_position(); fw, fh = fig.get_size_inches()
    fig.text(bb.x0 + dx * MM / fw, bb.y1 + dy * MM / fh, s, fontsize=ps.FS['letter'], fontweight='bold', ha='left', va='bottom')


def paired(ax, a, b, labs, cols, ylab):
    """paired values (one line per unit) for two conditions, with a two-sided Wilcoxon signed-rank bracket"""
    for u, v in zip(a, b): ax.plot([0, 1], [u, v], color=ps.PASTEL['neutral_mid'], lw=0.4, zorder=1)
    ax.scatter(np.zeros(len(a)), a, s=6, color=cols[0][0], edgecolor=cols[0][1], lw=0.5, zorder=2)
    ax.scatter(np.ones(len(b)), b, s=6, color=cols[1][0], edgecolor=cols[1][1], lw=0.5, zorder=2)
    ax.set_xticks([0, 1]); ax.set_xticklabels(labs); ax.set_xlim(-0.45, 1.45); ax.tick_params(axis='x', length=0); ax.set_ylabel(ylab)
    d = np.asarray(b) - np.asarray(a); return int((d > 0).sum()), len(d), wilcoxon(d).pvalue


# ════════════════════════ registration and OT pairing ════════════════════════
L = np.load(f'{S}/supp_align_links.npz', allow_pickle=True)
Rg = pd.read_csv(f'{S}/supp_align_registration.csv', dtype={'src': str, 'tgt': str}); Mt = pd.read_csv(f'{S}/supp_align_mantel.csv', dtype={'src': str, 'tgt': str})
Ch = pd.read_csv(f'{S}/supp_align_coherence.csv')
PK = ['fwd', 'ot50', 'rand']; PLAB = {'fwd': 'Nearest\ncell', 'ot50': 'Balanced\nOT', 'rand': 'Random'}
PCOL = {'fwd': ('#C9D8C6', '#5E7A5B'), 'ot50': ps.METHOD['DEVO spatial'], 'rand': (ps.PASTEL['neutral_light'], ps.PASTEL['neutral_dark'])}
Lk = np.load(f'{S}/supp_matching_links.npz'); Lc = pd.read_csv(f'{S}/supp_matching_locality.csv'); Fc = pd.read_csv(f'{S}/supp_matching_fidelity.csv')
Bc = pd.read_csv(f'{S}/supp_matching_benchmark.csv', dtype={'start': str, 'target': str})
GREYC = (ps.PASTEL['neutral_light'], ps.PASTEL['neutral_dark'])

fig = plt.figure(figsize=(180 * MM, 212 * MM))
G = fig.add_gridspec(5, 1, height_ratios=[38, 7, 40, 40, 44], hspace=0.55, left=0.07, right=0.985, top=0.975, bottom=0.07)
# a: 3D stacks
ga = SubGS(1, 3, G[0], wspace=0.0); A3 = []
for i, (s, t) in enumerate([('1', '11'), ('61', '70'), ('75', '93')]):
    k = f'{s}_{t}'; ax = fig.add_subplot(ga[i], projection='3d'); A3.append(ax)
    c0 = L[f'{k}__bg_tgt'].mean(0)
    for xy, cc, z in [(L[f'{k}__bg_src'], L[f'{k}__bg_src_ct'], 0), (L[f'{k}__bg_tgt'], L[f'{k}__bg_tgt_ct'], 1)]:
        ax.scatter(xy[:, 0] - c0[0], -(xy[:, 1] - c0[1]), z, s=0.7, lw=0, c=[CT[c] for c in cc], alpha=0.9, depthshade=False, rasterized=True)
    a_, b_ = L[f'{k}__src'] - c0, L[f'{k}__tgt'] - c0
    seg = [[(a_[j, 0], -a_[j, 1], 0), (b_[j, 0], -b_[j, 1], 1)] for j in range(len(a_))]
    lc = Line3DCollection(seg, colors=[CT[c] for c in L[f'{k}__ct']], linewidths=0.3, alpha=0.75); lc.set_rasterized(True); ax.add_collection3d(lc)
    ax.view_init(elev=24, azim=-60); ax.set_box_aspect((1, 0.85, 0.75), zoom=1.35); ax.set_axis_off(); ax.set_zlim(0, 1)
    ax.text2D(0.5, 0.97, f'{AGE[s]:g} → {AGE[t]:g} months (mouse {s} → {t})', transform=ax.transAxes, ha='center', fontsize=ps.FS['tick'])
    ax.text2D(0.93, 0.7, f'{AGE[t]:g} mo', transform=ax.transAxes, fontsize=ps.FS['annot']); ax.text2D(0.93, 0.22, f'{AGE[s]:g} mo', transform=ax.transAxes, fontsize=ps.FS['annot'])
axl = fig.add_subplot(G[1]); axl.axis('off')
axl.legend([plt.Line2D([], [], ls='', marker='o', ms=3, mfc=CT[c], mec='none') for c in CT], [ctn(c) for c in CT], loc='center', ncol=6,
           handletextpad=0.2, columnspacing=0.9, labelspacing=0.3)
# b: registration check | c: links of three pairing rules
gb = SubGS(1, 2, G[2], width_ratios=[1, 3.3], wspace=0.25)
ax = fig.add_subplot(gb[0]); W = Rg.pivot_table(index=['src', 'tgt'], columns='coords', values='same_region')
wb, nb, pb = paired(ax, W['centred only'] * 100, W['registered'] * 100, ['Centred\nonly', 'Registered'], [GREYC, ps.METHOD['DEVO spatial']],
                 'Nearest target cell in\nthe same region (%)')
ax.set_ylim(40, 80); bracket(ax, 0, 1, 76, f'{wb}/{nb}, {fp(pb)}', h=1.0); axb = ax
gc = SubGS(1, 3, gb[1], wspace=0.04); bg = Lk['bg']; c0 = bg.mean(0); axc = []
for i, k in enumerate(PK):
    ax = fig.add_subplot(gc[i]); axc.append(ax)
    ax.scatter(bg[:, 0] - c0[0], -(bg[:, 1] - c0[1]), s=0.15, lw=0, color=ps.PASTEL['neutral_light'], rasterized=True)
    a, b = Lk[f'{k}_src'] - c0, Lk[f'{k}_tgt'] - c0
    for (x0, y0), (x1, y1) in zip(a, b): ax.plot([x0, x1], [-y0, -y1], color=PCOL[k][1], lw=0.25, alpha=0.6, rasterized=True)
    ax.scatter(a[:, 0], -a[:, 1], s=0.8, lw=0, color='k', rasterized=True)
    med = Lc[Lc.pairing == k].median_dist_um.median()
    ax.set_title(f"{PLAB[k].replace(chr(10), ' ')}\nmedian pair distance {med:,.0f} µm", fontsize=ps.FS['tick'], pad=2)
    ax.set_aspect('equal'); ax.set_xticks([]); ax.set_yticks([]); [q.set_visible(False) for q in ax.spines.values()]
ax.plot([2600, 3600], [-3300, -3300], color='k', lw=0.8); ax.text(3100, -3450, '1 mm', ha='center', va='top', fontsize=ps.FS['annot'])
# d: locality and coverage | e: fidelity of the taught change
gd = SubGS(1, 4, G[3], wspace=0.62)
PLAB_ = {'fwd': 'Nearest\ncell', 'ot50': 'Balanced\nOT', 'rand': 'Random'}; axd = []
for j, (col, lab) in enumerate([('same_region', "Pairs in the source\ncell's region (%)"), ('targets_used', 'Target cells used (%)')]):
    ax = fig.add_subplot(gd[j]); axd.append(ax)
    ps.violins(ax, PK, {k: Lc[Lc.pairing == k][col] * 100 for k in PK}, PLAB, colors=PCOL); ax.set_ylabel(lab); ax.set_ylim(0, 105); ax.tick_params(axis='x', labelsize=ps.FS['annot'])
ax = fig.add_subplot(gd[2]); axe = ax
ps.violins(ax, PK, {k: Fc[Fc.pairing == k].r for k in PK}, PLAB, colors=PCOL); ax.set_ylabel('Paired vs real\nmean change (r)'); ax.set_ylim(-0.2, 1.0); ax.tick_params(axis='x', labelsize=ps.FS['annot'])
ax = fig.add_subplot(gd[3])
ps.violins(ax, PK, {k: np.log2(Fc[Fc.pairing == k].size_ratio) for k in PK}, PLAB, colors=PCOL); ax.tick_params(axis='x', labelsize=ps.FS['annot'])
ax.axhline(0, color=ps.PASTEL['neutral_mid'], lw=0.5, ls=(0, (2, 1.5))); ax.set_ylabel('Paired change size /\nreal change (log2)')
# f: rollout benchmark per pairing | g: within-cell-type coherence | h: Mantel
gf = SubGS(1, 3, G[4], width_ratios=[2.3, 1.6, 0.9], wspace=0.55)
ax = fig.add_subplot(gf[0]); axf = ax; W = Bc.pivot_table(index=['start', 'target'], columns='arm', values='age')
keys = ['lr'] + [f'{m}_{k}' for k in PK for m in ('nosp', 'sp')]; pos = [0, 1.3, 2.1, 3.4, 4.2, 5.5, 6.3]
COLS = {'lr': ps.METHOD['LR'], **{f'nosp_{k}': (ps.PASTEL['ours_tiny'], PCOL[k][1]) for k in PK}, **{f'sp_{k}': PCOL[k] for k in PK}}
ps.violins(ax, keys, {k: W[k] for k in keys}, {k: '' for k in keys}, colors=COLS, positions=pos, width=0.62)
ax.set_xticks([0, 1.7, 3.8, 5.9]); ax.set_xticklabels(['Linear\nregression'] + [PLAB[k] for k in PK])
for x0, x1, k in [(1.3, 2.1, 'fwd'), (3.4, 4.2, 'ot50'), (5.5, 6.3, 'rand')]:
    d = W[f'sp_{k}'] - W[f'nosp_{k}']; bracket(ax, x0, x1, 0.80, f"{int((d > 0).sum())}/{len(d)}, {fp(wilcoxon(d).pvalue)}", h=0.015)
d = W['sp_ot50'] - W['sp_fwd']; bracket(ax, 2.1, 4.2, 0.89, f"{int((d > 0).sum())}/{len(d)}, {fp(wilcoxon(d).pvalue)}", h=0.015)
d = W['sp_ot50'] - W['sp_rand']; bracket(ax, 4.2, 6.3, 0.98, f"{int((d > 0).sum())}/{len(d)}, {fp(wilcoxon(d).pvalue)}", h=0.015)
ax.set_ylim(0.2, 0.92); ax.set_yticks([0.2, 0.4, 0.6, 0.8]); ax.set_ylabel('Section Δ-PCC\n(50 age genes)')
ax.legend([plt.Rectangle((0, 0), 1, 1, fc=ps.PASTEL['ours_tiny'], ec=ps.PASTEL['neutral_dark'], lw=0.6),
           plt.Rectangle((0, 0), 1, 1, fc=ps.PASTEL['neutral_mid'], ec=ps.PASTEL['neutral_dark'], lw=0.6)],
          ['Devo no spatial (left)', 'Devo spatial (right)'], loc='upper left', bbox_to_anchor=(0.0, -0.3), ncol=2, handlelength=1.0)
ax = fig.add_subplot(gf[1]); axg = ax; C = Ch.sort_values('n').reset_index(drop=True); yy = np.arange(len(C))
ax.hlines(yy, C.cos_random, C.cos_ot, color=ps.PASTEL['neutral_mid'], lw=0.5)
ax.scatter(C.cos_random, yy, s=6, color=GREYC[0], edgecolor=GREYC[1], lw=0.5, label='Random, same cell type', zorder=2)
ax.scatter(C.cos_ot, yy, s=6, color=ps.METHOD['DEVO spatial'][0], edgecolor=ps.METHOD['DEVO spatial'][1], lw=0.5, label='OT pair', zorder=3)
ax.set_yticks(yy); ax.set_yticklabels([ctn(c) for c in C.celltype], fontsize=ps.FS['annot']); ax.set_ylim(-0.7, len(C) - 0.3)
ax.set_xlabel('Source–target cosine'); ax.legend(loc='upper center', bbox_to_anchor=(0.4, -0.3), ncol=2, handletextpad=0.1, columnspacing=0.6, fontsize=ps.FS['annot'])
dg = C.cos_ot - C.cos_random; gtxt = f'{int((dg > 0).sum())}/{len(dg)}, {fp(wilcoxon(dg).pvalue)}'
ax.set_title(f'OT > random: {gtxt}', fontsize=ps.FS['annot'], pad=2)
ax = fig.add_subplot(gf[2]); axh = ax
w, n, p = paired(ax, Mt.mantel_random, Mt.mantel_ot, ['Random', 'OT'], [GREYC, ps.METHOD['DEVO spatial']], 'Mantel r')
ax.set_ylim(0.4, 0.75); bracket(ax, 0, 1, 0.71, f'{w}/{n}, {fp(p)}', h=0.008)
fig.canvas.draw()
for ax, s, dx in [(A3[0], 'a', -2), (axb, 'b', -14), (axc[0], 'c', -4), (axd[0], 'd', -14), (axe, 'e', -14), (axf, 'f', -14), (axg, 'g', -26), (axh, 'h', -13)]:
    letter(fig, ax, s, dx)
ps.save(fig, f'{SUP}/figS13_composite')
print('A: registration', wb, nb, pb, 'Mantel', w, n, p, Mt[['mantel_ot', 'mantel_random']].mean().round(3).to_dict(), 'coherence', gtxt)

