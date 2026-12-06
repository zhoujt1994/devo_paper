#!/usr/bin/env python
"""Figure 4G, 4H, 4I and Figure S12A, S12B, S12C, S12E, S12F: tissue defects of knockouts at later stages, predicted by
models that saw the knockout only up to 24 hpf (test 7_H4xS2, predicted from 18-hpf control cells).

  abundance   Figure S12A (two scatter axes) and S12F (bar axes). Predicted against measured log2 fold change in cell-type
              abundance relative to plate-matched control embryos. Each dot is a cell type; the gray line is the range over
              single measured embryos. Bars: Pearson r per held-out combination (n = 8), mean and s.e.m., all dots drawn.
  depletion   Row 1 (tbx16+msgn1, 36 hpf) = Figure S12B and S12C; row 2 (cdx4+cdx1a, 36 hpf) = Figure 4G and 4H.
              t-SNE of 8,000 plate-matched control cells: the four cell types with the lowest mean measured depletion score,
              the depletion score from measured knockout cells and from Devo-generated cells, and the mean score per cell
              type (cell types with >= 30 of the control cells), predicted against measured. The color limit is the 99th
              percentile of the absolute measured score, rounded up.
  timecourse  Four axes; tbx16+msgn1 (mature fast and slow muscle) = Figure S12E, cdx4+cdx1a (periderm, fin fold) = Figure 4I.
              Fraction of cells of a type from 18 to 36 hpf with and without the knockout. Line = mean of three training
              seeds, band = minimum to maximum. Both lines start from the fraction among the 18-hpf source cells. Diamonds =
              measured, all embryos; small dots = single embryos; shading = stages at which the knockout was in training.

The tables are computed from cells upstream (step 3 of methods/4b_05_zebrafish_tissue_defects.md); this script only draws them.

Input   source_data/zebrafish/fig5_e_abundance.csv, fig5_e_abundance_r.csv
        source_data/zebrafish/fig5_f_depletion.csv (one row per control cell), fig5_f_depletion_ct.csv (per cell type)
        source_data/zebrafish/fig5_g_timecourse.csv
Output  panels/FigureS12/figS12af_abundance.pdf, panels/Figure4/fig4gh_figS12bc_depletion.pdf,
        panels/Figure4/fig4i_figS12e_timecourse.pdf

Usage   python plot_knockout_biology.py [abundance depletion timecourse]     (default: all three)
"""
import sys

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator
from scipy.stats import pearsonr

from zs_common import DATA, PAL, FAM, nm, save

EX = ['tbx16+msgn1@36', 'cdx4+cdx1a@36']                           # the two knockouts shown
FAMS = ['lat_sc', 'state', 'cellflow', 'identity', 'ctrl_tgtstage']  # ctrl_tgtstage = control cells of the target stage
GCOL = {'mesoderm': '#D1495B', 'ectoderm': '#00798C', 'endoderm': '#EDAE49'}
# the two most depleted cell types of each knockout at 36 hpf
HCT = {'tbx16+msgn1': ['mature fast muscle', 'mature slow muscle'], 'cdx4+cdx1a': ['periderm', 'fin fold']}


def panel_abundance():
    D = pd.read_csv(DATA / 'fig5_e_abundance.csv')
    R = pd.read_csv(DATA / 'fig5_e_abundance_r.csv')
    fig = plt.figure(figsize=(7.6, 2.5))
    gs = fig.add_gridspec(1, 4, width_ratios=[1, 1, 0.3, 1], wspace=0.45)
    axs = [fig.add_subplot(gs[j]) for j in (0, 1, 3)]
    lax = fig.add_subplot(gs[2])
    lax.axis('off')
    for ax, tgt in zip(axs, EX):
        d = D[D.target == tgt].fillna({'germ_layer': ''})
        lim = 3.5
        ax.plot([-lim, lim], [-lim, lim], lw=0.6, color='0.6', ls='--', zorder=1)
        # range over single measured embryos, drawn at the Devo value
        ax.hlines(d.lat_sc, d.embryo_min.clip(-lim, lim), d.embryo_max.clip(-lim, lim), color='0.82', lw=0.8, zorder=2)
        ax.scatter(d.measured, d.lat_sc, s=12, c=[GCOL.get(x, '0.5') for x in d.germ_layer], lw=0, zorder=3, rasterized=True)
        # label the two cell types with the largest absolute measured change
        for j, (_, r) in enumerate(d.reindex(d.measured.abs().sort_values(ascending=False).index[:2]).iterrows()):
            neg = r.measured < 0
            t_ = r.ct if len(r.ct) <= 26 else r.ct[:24] + '...'
            ax.annotate(t_, (r.measured, r.lat_sc), fontsize=6.5,
                        xytext=(-2.9, 2.9 - 0.6 * j) if not neg else (-0.6, -2.6 - 0.6 * j),
                        textcoords='data', arrowprops=dict(arrowstyle='-', lw=0.4, color='0.4'), ha='left')
        ax.set_xlim(-lim, lim)
        ax.set_ylim(-lim, lim)
        ax.set_box_aspect(1)
        ax.set_xticks([-2, 0, 2])
        ax.set_yticks([-2, 0, 2])
        ax.set_xlabel('Measured log2 FC')
        ax.set_title(f"{tgt.replace('@', ' ')} hpf, r = {R.set_index('target').loc[tgt, 'lat_sc']:.2f}", fontsize=8.5,
                     fontstyle='italic')
    axs[0].set_ylabel('Devo, predicted log2 FC')
    for gname, c in list(GCOL.items()) + [('other', '0.5')]:
        lax.scatter([], [], color=c, s=14, label=gname)
    lax.plot([], [], color='0.82', lw=0.8, label='single\nembryos')
    lax.legend(frameon=False, fontsize=6.5, loc='center left', bbox_to_anchor=(-0.9, 0.5), handletextpad=0.3, borderaxespad=0)
    ax = axs[2]
    rng = np.random.default_rng(0)
    cols = FAMS + ['single_embryo']
    names = [nm(f) for f in FAMS[:4]] + ['Target Ctrl', 'Single embryo']
    colr = [PAL[FAM[f]] for f in FAMS[:4]] + ['#E39B2D', '0.3']
    for i, c in enumerate(cols):
        v = R[c].values
        ax.bar(i, v.mean(), yerr=v.std(ddof=1) / np.sqrt(len(v)), color=colr[i], width=0.7, capsize=2, error_kw=dict(lw=0.8),
               zorder=1)
        ax.scatter(i + rng.uniform(-0.18, 0.18, len(v)), v, s=7, color='k', lw=0, zorder=3, rasterized=True)   # n = 8
    ax.set_xticks(range(len(cols)))
    ax.set_xticklabels(names, rotation=45, ha='right', rotation_mode='anchor')
    ax.axhline(0, lw=0.6, color='k')
    ax.set_ylabel('Abundance log2 FC, r')
    ax.set_box_aspect(1)
    ax.spines[['top', 'right']].set_visible(False)
    save(fig, 'FigureS12', 'figS12af_abundance')


def panel_depletion():
    from ALLCools.plot import categorical_scatter
    A = pd.read_csv(DATA / 'fig5_f_depletion.csv')
    CT = pd.read_csv(DATA / 'fig5_f_depletion_ct.csv')
    fig = plt.figure(figsize=(8.6, 4.6))
    gs = fig.add_gridspec(2, 5, width_ratios=[1, 1, 1, 0.5, 0.9], wspace=0.08, hspace=0.6)
    for r_, tgt in enumerate(EX):
        d = A[A.target == tgt].copy()
        C = CT[CT.target == tgt].set_index('ct')
        axs = [fig.add_subplot(gs[r_, j]) for j in range(5)]
        top = list(C.measured.sort_values().index[:4])       # the four most depleted cell types
        d['hl'] = d.ct.where(d.ct.isin(top), 'other')
        pal = dict(zip(top, ['#D1495B', '#EDAE49', '#00798C', '#8E5BA8']))
        pal['other'] = '0.8'
        categorical_scatter(data=d, ax=axs[0], coord_base='', x='x', y='y', hue='hl', palette=pal, s=1.5, axis_format=None,
                            rasterized=True)
        for ct_ in top:
            axs[0].scatter([], [], color=pal[ct_], s=10, label=ct_ if len(ct_) <= 30 else ct_[:28] + '...')
        axs[0].legend(frameon=False, fontsize=6, loc='upper center', bbox_to_anchor=(0.5, 0.02), handletextpad=0.1,
                      borderaxespad=0)
        v = float(np.ceil(np.percentile(np.abs(d.measured), 99)))
        for c_, (col, ttl) in enumerate([('measured', 'Measured'), ('lat_sc', 'Devo, predicted')], 1):
            sc = axs[c_].scatter(d.x, d.y, c=d[col].clip(-v, v), cmap='RdBu_r', vmin=-v, vmax=v, s=1.5, lw=0, rasterized=True)
            axs[c_].set_title(ttl, fontsize=8.5)
        axs[3].axis('off')
        cax = axs[3].inset_axes([0.05, 0.25, 0.12, 0.5])
        cb = fig.colorbar(sc, cax=cax)
        cb.set_ticks([-v, v])
        cb.set_ticklabels([f'{-v:.0f}', f'{v:.0f}'])
        cb.ax.tick_params(labelsize=7)
        cb.ax.set_title('Depletion\nscore', fontsize=7, loc='left')
        for ax in axs[:3]:
            ax.set_xticks([])
            ax.set_yticks([])
            for sp in ax.spines.values():
                sp.set_visible(False)
        axs[0].set_title('Control, 36 hpf', fontsize=8.5)
        axs[0].set_ylabel(tgt.replace('@', ' ') + ' hpf', fontstyle='italic')
        ax = axs[4]
        lim = 4.5
        ax.plot([-lim, lim], [-lim, lim], lw=0.6, color='0.6', ls='--')
        ax.scatter(C.measured, C.lat_sc, s=10, color=PAL['Devo'], lw=0, rasterized=True)
        ax.annotate(top[0], (C.measured[top[0]], C.lat_sc[top[0]]), fontsize=6, xytext=(-4.2, 3.6), textcoords='data',
                    arrowprops=dict(arrowstyle='-', lw=0.4, color='0.4'))
        ax.set_xlim(-lim, lim)
        ax.set_ylim(-lim, lim)
        ax.set_box_aspect(1)
        ax.set_xticks([-3, 0, 3])
        ax.set_yticks([-3, 0, 3])
        ax.set_xlabel('Measured')
        ax.set_ylabel('Devo, predicted', labelpad=1)
        ax.set_title(f'Per cell type, r = {pearsonr(C.measured, C.lat_sc)[0]:.2f}', fontsize=8.5)
    save(fig, 'Figure4', 'fig4gh_figS12bc_depletion')


def panel_timecourse():
    D = pd.read_csv(DATA / 'fig5_g_timecourse.csv')
    fig, axs = plt.subplots(1, 4, figsize=(7.6, 1.6))
    j = 0
    COL = {'control': '0.45', 'knockout': PAL['Devo']}
    DX = {'control': -0.45, 'knockout': 0.45}      # control and knockout markers are shifted apart by 0.45 h each
    for k, cts in HCT.items():
        for ct in cts:
            ax = axs[j]
            j += 1
            d = D[(D.ko == k) & (D.ct == ct)]
            # common start of both lines: fraction among the 18-hpf control source cells under the same assignment rule
            s0 = 100 * d[(d.line == 'control') & (d.kind == 'measured_1nn') & (d.hpf == 18)].p.iloc[0]
            for line in ('control', 'knockout'):
                x = d[d.line == line]
                pr = 100 * x[x.kind == 'predicted'].groupby('hpf').p.agg(['mean', 'min', 'max'])
                pr.loc[18] = s0
                pr = pr.sort_index()
                ax.fill_between(pr.index, pr['min'], pr['max'], color=COL[line], alpha=0.25, lw=0)
                ax.plot(pr.index, pr['mean'], color=COL[line], lw=1.2, marker='o', ms=2.2)
                e = x[x.kind == 'embryo']
                rng = np.random.default_rng(0)
                ax.scatter(e.hpf + DX[line] + rng.uniform(-0.25, 0.25, len(e)), 100 * e.p, s=3, color=COL[line], lw=0, alpha=0.5,
                           rasterized=True)
                me = x[x.kind == 'measured']
                ax.scatter(me.hpf + DX[line], 100 * me.p, s=22, marker='D', facecolor='white', edgecolor=COL[line], lw=1.0,
                           zorder=4)
            ax.axvspan(16.5, 25, color='0.94', lw=0, zorder=0)
            ax.set_xlim(16.5, 37.5)
            ax.set_xticks([18, 24, 30, 36])
            ax.set_xlabel('hpf')
            ax.set_ylim(bottom=0)
            ax.yaxis.set_major_locator(MaxNLocator(4))
            ax.set_title(f'{k}\n{ct}', fontsize=8, fontstyle='italic')
    axs[0].set_ylabel('Cells (%)')
    H_ = [Line2D([], [], color=COL['control'], lw=1.2, marker='o', ms=2.2, label='Control, Devo'),
          Line2D([], [], color=COL['knockout'], lw=1.2, marker='o', ms=2.2, label='Knockout, Devo'),
          Line2D([], [], marker='D', ls='', mfc='white', mec='0.3', ms=4.5, label='Measured, all embryos'),
          Line2D([], [], marker='o', ls='', color='0.5', ms=2, label='Measured, single embryo')]
    axs[-1].legend(handles=H_, frameon=False, fontsize=7, loc='upper left', bbox_to_anchor=(1.0, 1.0))
    fig.subplots_adjust(wspace=0.42)
    save(fig, 'Figure4', 'fig4i_figS12e_timecourse')


if __name__ == '__main__':
    for p in (sys.argv[1:] or ['abundance', 'depletion', 'timecourse']):
        globals()[f'panel_{p}']()
