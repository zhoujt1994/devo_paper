"""Figure S15A to S15D and S15F: use of the microenvironment (niche) by Devo spatial, and age scores of real cells by region.

  A  error reduction with the cell's own niche over all sampled cells, against three reference niches
  B  error reduction per cell type against the accuracy of Devo no spatial for that cell type (open symbols: q >= 0.05)
  C  share of the attribution of each niche gene against the fraction of its variance explained by brain region (eta squared)
  D  share of the niche variance of each gene that is due to the cell-type composition of the neighbours and to expression within
     cell types: the 15 genes with the largest attribution and the attribution-weighted mean over all 300 genes
  F  age score of real cells against age per region for four cell types: LOESS curve per region with a 95% bootstrap band
     (regions with fewer than 10 mice are drawn as dots); P = F-test of the age x region interaction

Input   source_data/aging/{b_pooled_gain.csv, p_gain_vs_nospatial.csv, d_gene_ig_vs_region.csv, ij_composition_split.csv,
        l_region_age_score.csv, l_region_age_fit_lines.csv, l_region_age_tests_fixedeffects.csv}
Output  panels/FigureS15/{figS15a_pooled_gain, figS15b_gain_vs_nospatial, figS15c_ig_vs_region, figS15d_composition_split,
        figS15f_region_age_fit}.{svg,pdf,png}
"""
import os, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))               # code/
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'aging'))     # paperstyle.py, page_style.py
from common.paths import SRC, out
import numpy as np, pandas as pd
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm, Normalize
from scipy.stats import spearmanr
import paperstyle as ps

ps.setup(); MM = ps.MM; FS = ps.FS; S = str(SRC / 'aging'); OUT = str(out('FigureS15', 'x').parent)
SP_FILL, SP_EDGE = ps.METHOD['DEVO spatial']; GREY = ps.PASTEL['neutral_mid']
DIV = LinearSegmentedColormap.from_list('div', [ps.PASTEL['baseline_dark'], ps.PASTEL['baseline_soft'], '#F6F6F8', SP_FILL, SP_EDGE])
fmtp = lambda p: 'P < 1e-16' if p < 1e-16 else (f'P = {p:.1e}' if p < 0.001 else f'P = {p:.3f}')
out = {}


def finish(fig, key):
    ps.save(fig, f'{OUT}/{key}'); out[key] = ps.check_fonts(f'{OUT}/{key}.svg')


CTL = lambda c: c.replace('Neuron-Excitatory', 'Excitatory neuron').replace('Neuron-Inhibitory', 'Inhibitory neuron').replace('Neuron-MSN', 'MSN')

# A ── pooled over all sampled cells
B = pd.read_csv(f'{S}/b_pooled_gain.csv')
fig, ax = plt.subplots(figsize=(44 * MM, 42 * MM))
lab = ['Other cell,\nsame type', 'Other cell,\nsame type\nand region', 'Typical\nniche']
ax.bar(range(3), B.gain * 100, width=0.62, color=SP_FILL, edgecolor=SP_EDGE, lw=0.6)
for i, r in B.iterrows(): ax.text(i, r.gain * 100 + 0.15, f'{r.gain * 100:.1f}%', ha='center', va='bottom', fontsize=FS['annot'])
ax.set_xticks(range(3)); ax.set_xticklabels(lab, fontsize=FS['annot']); ax.tick_params(axis='x', length=0)
ax.set_ylabel('Error reduction with own niche (%)'); ax.set_ylim(0, B.gain.max() * 100 * 1.25)
ax.set_title(f'{int(B.n_cells[0]):,} cells; all {fmtp(B.p.max())}', fontsize=FS['annot'])
finish(fig, 'figS15a_pooled_gain')

# C ── all genes: attribution against region specificity
Dg = pd.read_csv(f'{S}/d_gene_ig_vs_region.csv'); rho = spearmanr(Dg.share_abs_IG, Dg.region_eta2)
fig, ax = plt.subplots(figsize=(48 * MM, 44 * MM))
ax.scatter(Dg.region_eta2, Dg.share_abs_IG * 100, s=5, color=ps.PASTEL['baseline_soft'], edgecolor=ps.PASTEL['baseline_dark'], lw=0.3, rasterized=True)
top = Dg.sort_values('share_abs_IG', ascending=False).head(6)
ax.scatter(top.region_eta2, top.share_abs_IG * 100, s=9, color=SP_FILL, edgecolor=SP_EDGE, lw=0.5, zorder=3)
off = {'Gfap': (-0.03, 1.0, 'right'), 'Slc17a7': (-0.03, 1.0, 'right'), 'Thbs4': (-0.03, 1.0, 'right'), 'Crym': (-0.03, 1.0, 'right'),
       'Stmn2': (-0.03, 1.12, 'right'), 'Drd2': (0.0, 0.62, 'center')}
for r in top.itertuples():
    dx, fy, ha = off[r.gene]
    ax.text(r.region_eta2 + dx, r.share_abs_IG * 100 * fy, r.gene, ha=ha, va='center', fontsize=FS['annot'], fontstyle='italic')
ax.set_yscale('log'); ax.yaxis.set_major_locator(plt.FixedLocator([0.03, 0.1, 0.3, 1, 3])); ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f'{v:g}'))
ax.yaxis.set_minor_formatter(plt.NullFormatter()); ax.set_xlabel('Region η² of the niche gene'); ax.set_ylabel('Share of niche attribution (%)'); ax.set_xlim(-0.02, 1.0)
ax.set_title(f'{len(Dg)} genes; Spearman {rho[0]:.2f}, {fmtp(rho[1])}', fontsize=FS['annot'])
finish(fig, 'figS15c_ig_vs_region')

# D ── composition and within-type share of each niche gene (top 15 by attribution + attribution-weighted mean over 300 genes)
IJ = pd.read_csv(f'{S}/ij_composition_split.csv')
lab_ij = ['Weighted mean' if g.startswith('Weighted') else g for g in IJ.gene]
yy = np.arange(len(IJ))[::-1].astype(float); yy[1:] -= 0.6                     # gap under the summary row
comp = IJ.r2_composition.clip(0, 1) * 100
fig, ax = plt.subplots(figsize=(52 * MM, 62 * MM))
ax.barh(yy, comp, height=0.7, color=ps.PASTEL['neutral_light'], edgecolor=ps.PASTEL['neutral_dark'], lw=0.4, label='Neighbour composition')
ax.barh(yy, 100 - comp, left=comp, height=0.7, color=SP_FILL, edgecolor=SP_EDGE, lw=0.4, label='Within-type expression')
for yi, c in zip(yy, comp): ax.text(c - 1.5, yi, f'{c:.0f}', ha='right', va='center', fontsize=FS['annot'], color=ps.PASTEL['neutral_dark'])
ax.set_yticks(yy); ax.set_yticklabels(lab_ij)
for t, g in zip(ax.get_yticklabels(), IJ.gene):
    if g.startswith('Weighted'): t.set_fontweight('bold')
    else: t.set_fontstyle('italic')
ax.tick_params(axis='y', length=0); ax.set_xlim(0, 100); ax.set_xlabel('Share of niche variance (%)')
ax.legend(loc='lower center', bbox_to_anchor=(0.5, 1.0), ncol=1, handletextpad=0.3, borderaxespad=0.1)
finish(fig, 'figS15d_composition_split')

RO = ['CTX_L1/MEN', 'CTX_L2/3', 'CTX_L4/5/6', 'STR_CP/ACB', 'STR_LS/NDB', 'CC/ACO', 'VEN']
RL = ['CTX L1/MEN', 'CTX L2/3', 'CTX L4–6', 'STR CP/ACB', 'STR LS/NDB', 'CC/ACO', 'VEN']
L = pd.read_csv(f'{S}/l_region_age_score.csv', dtype={'mouse': str})
LT = pd.read_csv(f'{S}/l_region_age_tests_fixedeffects.csv').set_index('celltype')
RCOL = {'CTX_L1/MEN': '#B4C0E4', 'CTX_L2/3': '#7884B4', 'CTX_L4/5/6': '#484878', 'STR_CP/ACB': '#9DB89A', 'STR_LS/NDB': '#5E8C61',
        'CC/ACO': '#B5566F', 'VEN': '#D9A441'}
RLAB = dict(zip(RO, RL))

# F ── LOESS curve per region over the age range of that region, with a 95% bootstrap band (l_region_age_fit_lines.csv)
FL = pd.read_csv(f'{S}/l_region_age_fit_lines.csv')
fig, axs = plt.subplots(1, 4, figsize=(150 * MM, 40 * MM), sharey=True, gridspec_kw=dict(wspace=0.12))
for ax, c in zip(axs, ['Astrocyte', 'Neuron-Inhibitory', 'Microglia', 'Oligodendrocyte']):
    for r_ in RO:
        g = FL[(FL.celltype == c) & (FL.region == r_)]
        if g.empty: continue
        if g.n_points.iloc[0] < 10:                                         # too few mice to smooth (microglia at VEN, 6): mouse means as dots
            p_ = L[(L.celltype == c) & (L.region == r_)]; ax.scatter(p_.age, p_.score, s=5, color=RCOL[r_], lw=0, zorder=3); continue
        ax.fill_between(g.age, g.ci_low, g.ci_high, color=RCOL[r_], alpha=0.18, lw=0, zorder=1)
        ax.plot(g.age, g.fit, color=RCOL[r_], lw=1.2 if r_ in ('CC/ACO', 'VEN') else 0.9, zorder=3)
    ax.set_title(f"{c.replace('Neuron-', '').replace('Inhibitory', 'Inhibitory neuron')}\nage × region {fmtp(LT.loc[c, 'p_age_x_region'])}",
                 fontsize=FS['annot'])
    ax.set_xlabel('Age (months)'); ax.set_xticks([0, 10, 20, 30])
axs[0].set_ylabel('Age score (real cells)')
hd = [plt.Line2D([], [], color=RCOL[r_], lw=1.2) for r_ in RO]
fig.legend(hd, [RLAB[r_] for r_ in RO], loc='center left', bbox_to_anchor=(0.905, 0.5), handlelength=1.4, borderaxespad=0.1)
finish(fig, 'figS15f_region_age_fit')

# B ── per cell type: own-niche error reduction (against another cell of the same type) and the accuracy of Devo no spatial
#    (Pearson r over the 50 age genes, mean over the two long rollouts and the regions of the cell type)
P_ = pd.read_csv(f'{S}/p_gain_vs_nospatial.csv')
fig, ax = plt.subplots(figsize=(62 * MM, 54 * MM))
sig = (P_.q_type < 0.05).values
ax.scatter(P_.acc_nospatial[sig], P_.gain_type[sig] * 100, s=14, color=SP_FILL, edgecolor=SP_EDGE, lw=0.5, zorder=3)
ax.scatter(P_.acc_nospatial[~sig], P_.gain_type[~sig] * 100, s=14, color='white', edgecolor=SP_EDGE, lw=0.6, zorder=3)
b1, b0 = np.polyfit(P_.acc_nospatial, P_.gain_type * 100, 1); xs = np.array([0.49, 0.78])
ax.plot(xs, b0 + b1 * xs, color=GREY, lw=0.6, ls='--', zorder=1)
OFF = {'Astrocyte': (0.006, 0, 'left'), 'Neuron-Inhibitory': (0.006, 0, 'left'), 'Microglia': (0.006, 0, 'left'), 'OPC': (0.006, -0.5, 'left'),
       'Oligodendrocyte': (0.006, 0, 'left'), 'Neuron-Excitatory': (0.006, 0, 'left'), 'Pericyte': (0.006, 0.3, 'left'), 'NSC': (0.006, 0.4, 'left'),
       'Endothelial': (0.006, -0.4, 'left'), 'VLMC': (-0.006, 0.5, 'right'), 'Macrophage': (0.0, -0.8, 'center'), 'Neuron-MSN': (0.006, -0.5, 'left'),
       'Neuroblast': (0.0, 0.8, 'center'), 'VSMC': (0.006, -0.3, 'left'), 'Ependymal': (0.006, 0, 'left')}
for _, r in P_.iterrows():
    dx, dy, ha = OFF[r.celltype]
    ax.text(r.acc_nospatial + dx, r.gain_type * 100 + dy, CTL(r.celltype), ha=ha, va='center', fontsize=FS['annot'], color=ps.PASTEL['neutral_dark'])
rs = spearmanr(P_.acc_nospatial, P_.gain_type)
ax.text(0.98, 0.97, f"Spearman r = {rs[0]:.2f}\n{fmtp(rs[1])}, n = {len(P_)}", transform=ax.transAxes, ha='right', va='top', fontsize=FS['annot'])
ax.axhline(0, color=GREY, lw=0.5, zorder=0)
ax.set_xlabel('Devo no spatial accuracy (Pearson r, Fig. 5)'); ax.set_ylabel('Error reduction with own niche (%)')
ax.set_xlim(0.48, 0.80); ax.set_yticks([0, 5, 10, 15])
finish(fig, 'figS15b_gain_vs_nospatial')
for k, v in out.items(): print(k, 'fonts (pt):', v)
