#!/usr/bin/env python
"""Figure S6: genes that Devo uses to route progenitors between fates.

A  Fate bias of 600 primitive streak cells at E7.25: the fraction of the descendants of each cell, in the
   optimal-transport trajectories, that become rostral neuroectoderm (NE) and not nascent mesoderm.
   Groups: mesoderm-biased (bias <= 0.2), NE-biased (bias >= 0.8), mixed (between).
B  Real expression of seven regulators in the three groups: group mean minus the mean of all 600 cells,
   in units of the s.d. of the gene over the 600 cells.
C  Shift of the predicted fate when a gene is raised by one s.d. compared with lowered by one s.d. in the
   input, in percent of the difference between the two fates. Bar = mean of three training seeds, error bar
   = s.e.m., dots = seeds. Gray band = median absolute shift of random genes (mean over seeds).
D  Known regulators of four fate decisions. Columns: direction reported in the literature; difference
   between real cells of the two fates (standardized mean difference, mean of three seeds, shown from -1 to
   1); Spearman correlation between expression and fate bias in the source cells (shown from -0.5 to 0.5);
   attribution by Devo (Integrated Gradients) relative to the largest attribution of the population. An
   asterisk marks a gene outside the gene set that defines the predicted fate (|SMD| < 0.5). The marker at
   the right gives the call of the comparison between the literature and Devo.

Inputs (source_data/embryo/)
  gene_panel_1925.txt                                      gene order of the expression arrays
  fate_attribution/raw_ps7.25/ig_s{42,1,2}.npz             X = expression, pA = fate bias, sel = cell index
  fate_attribution/raw_ps7.25/perturb_s{42,1,2}.csv        d_up, d_down per gene
  fate_attribution/fate_literature_check.csv               known regulators of the four populations
  fate_attribution/fate_<population>_genes_s{42,1,2}.csv   smd_AvsB, in_readout per gene
Outputs panels/FigureS6/S6A_fate_bias.pdf, S6B_expression.pdf, S6C_perturbation.pdf,
        S6D_known_regulators.pdf, S6_plotted_values.csv
"""
import glob
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import style  # noqa: F401  (sets the matplotlib defaults)
from common.paths import SRC, out

import numpy as np
import pandas as pd
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

from pdf_images_to_rgb import convert as to_rgb

mpl.rcParams["font.size"] = 9
mpl.rcParams["axes.spines.top"] = False; mpl.rcParams["axes.spines.right"] = False

IN = SRC / 'embryo' / 'fate_attribution'; RAW = IN / 'raw_ps7.25'
GN = [g.upper() for g in (SRC / 'embryo' / 'gene_panel_1925.txt').read_text().split()]
gi = {g: i for i, g in enumerate(GN)}
LIT = pd.read_csv(IN / 'fate_literature_check.csv'); MM = dict(zip(LIT.gene, LIT.mouse))   # human -> mouse symbol
SHOW = ['SOX2', 'POU3F1', 'SP5', 'SNAI1', 'NKD1', 'ID1', 'MSX1']; idx = [gi[g] for g in SHOW]
assert all(g in MM for g in SHOW)
# fate A (NE in panels A to C) is red and fate B is blue in every panel
RED, BLUE, GRAY = '#B2182B', '#2166AC', '#9AA0A6'; CMAP = 'RdBu_r'


def save(fig, name):
    pdf = out('FigureS6', name + '.pdf')
    fig.savefig(pdf, transparent=True, dpi=300, bbox_inches='tight'); plt.close(fig)
    to_rgb(pdf, pdf)      # palette images are rewritten as RGB so that Illustrator keeps their colours
    print('saved', pdf)


def ends(cb, lo, hi):
    """Colour bar ticks at the two ends only."""
    cb.set_ticks([lo, hi]); cb.ax.tick_params(length=2)


Q = [np.load(RAW / f'ig_s{s}.npz') for s in ['42', '1', '2']]
pA = Q[0]['pA']; X = Q[0]['X'].astype(np.float32)
for q in Q[1:]:
    assert np.array_equal(q['sel'], Q[0]['sel'])          # the same cells in the three seeds
grp = np.where(pA >= .8, 'NE', np.where(pA <= .2, 'Meso', 'Mixed'))
GR = ['Meso', 'Mixed', 'NE']; COL = {'Meso': BLUE, 'Mixed': GRAY, 'NE': RED}
vals = []

# ---- A: fate bias of the source cells
fig, ax = plt.subplots(figsize=(1.9, 1.6)); b = np.linspace(0, 1, 26)
for g, lab in zip(GR, ['Mesoderm-biased', 'Mixed', 'NE-biased']):
    ax.hist(pA[grp == g], bins=b, color=COL[g], label=f'{lab} ({(grp == g).sum()})')
ax.set_xlabel('Fate bias, P(NE)'); ax.set_ylabel('Cells'); ax.set_xticks([0, 0.5, 1])
ax.set_xticklabels(['0', '0.5', '1']); ax.locator_params(axis='y', nbins=3)
ax.legend(frameon=False, fontsize=7.5, loc='upper center', handlelength=0.8, handletextpad=0.4, borderaxespad=0)
save(fig, 'S6A_fate_bias')

# ---- B: real expression by group; group mean minus the mean of all cells, in s.d. of the gene over all cells
ZS = np.array([[(X[grp == g][:, i].mean() - X[:, i].mean()) / X[:, i].std() for g in GR] for i in idx])
vz = round(float(np.ceil(np.abs(ZS).max() * 10) / 10), 1)
for k, g in enumerate(SHOW):
    vals += [dict(panel='B_v2', gene=MM[g], group=gr, value=ZS[k, j]) for j, gr in enumerate(GR)]
fig, ax = plt.subplots(figsize=(1.55, 1.9))
im = ax.imshow(ZS, cmap=CMAP, vmin=-vz, vmax=vz, aspect='auto', rasterized=True)
ax.set_xticks(range(3)); ax.set_xticklabels(GR, rotation=90); ax.tick_params(length=0)
for s_ in ax.spines.values():
    s_.set_visible(True)
ax.set_yticks(range(len(SHOW))); ax.set_yticklabels([MM[g] for g in SHOW], fontstyle='italic')
cb = fig.colorbar(im, ax=ax, fraction=0.09, pad=0.06); ends(cb, -vz, vz)
cb.set_ticklabels([f'{-vz:.1f}', f'{vz:.1f}']); cb.set_label('Expression (SD)', labelpad=-12)
save(fig, 'S6B_expression'); print('B colour limit', vz)

# ---- C: shift of the predicted fate, +1 s.d. against -1 s.d.
P = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(str(RAW / 'perturb_s*.csv')))]); P['e'] = (P.d_up - P.d_down) * 100
rnd = P[P.kind == 'random'].groupby('seed').e.apply(lambda e: e.abs().median()).mean()
fig, ax = plt.subplots(figsize=(1.9, 1.9)); y = np.arange(len(SHOW))[::-1]; rng = np.random.default_rng(0)
for k, g in enumerate(SHOW):
    e = P[P.gene == g].groupby('seed').e.mean().values; assert len(e) == 3
    ax.barh(y[k], e.mean(), 0.7, xerr=e.std(ddof=1) / np.sqrt(len(e)), color=RED if e.mean() > 0 else BLUE,
            error_kw=dict(lw=0.8, capsize=1.5), zorder=2)
    ax.scatter(e, y[k] + rng.uniform(-0.18, 0.18, len(e)), s=6, color='k', lw=0, zorder=3, rasterized=True)
    vals += [dict(panel='D', gene=MM[g], group=f'seed{j}', value=v) for j, v in enumerate(e)]
ax.axvspan(-rnd, rnd, color='0.8', lw=0, zorder=1); ax.axvline(0, color='k', lw=0.6)
ax.set_yticks(y); ax.set_yticklabels([MM[g] for g in SHOW], fontstyle='italic')
ax.set_xticks([-2, 0, 2]); ax.set_xlim(-2.9, 2.9)
ax.set_xlabel('Shift of predicted fate\n(% of fate difference)')
ax.text(0.02, 1.0, 'Meso', transform=ax.transAxes, color=BLUE, va='bottom', fontsize=8)
ax.text(0.98, 1.0, 'NE', transform=ax.transAxes, color=RED, ha='right', va='bottom', fontsize=8)
save(fig, 'S6C_perturbation'); print('random genes, median |effect| %.2f%%' % rnd)

# ---- D: known regulators in the four populations
POP = {'ps7.25': ('Primitive streak', 'NE', 'Mesoderm'), 'cle8.0': ('Caudal epiblast', 'NMP', 'Spinal cord'),
       'nc8.55': ('Neural crest', 'Glia', 'Osteoblast'), 'splM8.0': ('Splanchnic meso.', 'SHF', 'FHF')}
GENES = {(t, s_): pd.read_csv(IN / f'fate_{t}_genes_s{s_}.csv').set_index('gene') for t in POP for s_ in ['42', '1', '2']}
SMD = {t: sum(GENES[(t, s_)].smd_AvsB for s_ in ['42', '1', '2']) / 3 for t in POP}
RO = {t: GENES[(t, '42')].in_readout for t in POP}
nmax = LIT.groupby('branch').size().max()
fig, axs = plt.subplots(1, 4, figsize=(6.6, 2.2), gridspec_kw=dict(wspace=1.25, right=0.8))
for ax, (t, (ttl, fa, fb)) in zip(axs, POP.items()):
    T = LIT[LIT.branch == t].reset_index(drop=True); n = len(T); smd = SMD[t].reindex(T.gene).values
    assert all((abs(v) >= 0.5) == bool(RO[t][g]) for g, v in zip(T.gene, GENES[(t, '42')].smd_AvsB.reindex(T.gene)))
    Mx = np.c_[T.lit, np.clip(smd, -1, 1), np.clip(T.prim / 0.5, -1, 1), np.clip(T.ig, -1, 1)]
    im = ax.imshow(Mx, cmap=CMAP, vmin=-1, vmax=1, aspect='auto', rasterized=True)
    b0 = ax.get_position()                               # the same cell height in the four heat maps
    ax.set_position([b0.x0, b0.y1 - b0.height * n / nmax, b0.width, b0.height * n / nmax])
    for s_ in ax.spines.values():
        s_.set_visible(True)
    for i_, r in T.iterrows():
        mk = dict(agree=dict(marker='o', color='k'), weak=dict(marker='o', facecolor='none', edgecolor='k'),
                  opposite=dict(marker='x', color='k'))[r.call]
        ax.scatter([3.95], [i_], s=14, lw=0.8, clip_on=False, zorder=3, **mk)
        vals.append(dict(panel='E', gene=r.mouse, group=t, value=r.ig, literature=r.lit, priming=r.prim,
                         smd=smd[i_], in_readout=bool(RO[t][r.gene]), call=r.call))
    ax.set_xlim(-0.5, 3.5); ax.set_yticks(range(n))
    ax.set_yticklabels([m + ('' if RO[t][g] else '*') for g, m in zip(T.gene, T.mouse)], fontstyle='italic')
    ax.set_xticks(range(4)); ax.set_xticklabels(['Literature', 'Fates', 'Fate bias', 'Devo'], rotation=90)
    ax.tick_params(length=0)
    ax.annotate(ttl, (0.5, 1), xycoords='axes fraction', xytext=(0, 23), textcoords='offset points', ha='center',
                va='bottom', fontsize=8.5)
    ax.annotate(fa, (0.5, 1), xycoords='axes fraction', xytext=(0, 12), textcoords='offset points', ha='center',
                va='bottom', fontsize=8, color=RED)
    ax.annotate(fb, (0.5, 1), xycoords='axes fraction', xytext=(0, 2), textcoords='offset points', ha='center',
                va='bottom', fontsize=8, color=BLUE)
cax = fig.add_axes([0.86, 0.52, 0.015, 0.36]); cb = fig.colorbar(im, cax=cax); ends(cb, -1, 1)
cb.set_ticklabels(['Fate B', 'Fate A'])
h = [Line2D([], [], marker='o', color='k', ls='', ms=4, label='Agrees'),
     Line2D([], [], marker='o', mfc='none', color='k', ls='', ms=4, label='Not used'),
     Line2D([], [], marker='x', color='k', ls='', ms=4, label='Opposite')]
fig.legend(handles=h, frameon=False, fontsize=8, loc='upper left', bbox_to_anchor=(0.83, 0.45), handletextpad=0.2,
           borderaxespad=0)
save(fig, 'S6D_known_regulators')
# plotted values; the `panel` column keeps the labels of the working files (B_v2 = panel B, D = panel C, E = panel D)
pd.DataFrame(vals).to_csv(out('FigureS6', 'S6_plotted_values.csv'), index=False); print(LIT.call.value_counts().to_dict())
