"""Figure 6B to 6E: predicted progression from precursor lesions to lung adenocarcinoma (LUAD) in the held-out patients.

  B  population DEG delta-PCC per held-out patient (bar = mean, symbols = patients)
  C  per-cell-type DEG delta-PCC over 12 patient x source cell type groups; stars from the two-sided Wilcoxon signed-rank P in
     b_celltype_tests.csv
  D  LUAD cell-type composition predicted for each held-out patient against the real paired LUAD spots, with the Jensen-Shannon
     divergence to the real composition above each bar
  E  smoothed maps of three genes in the held-out AIS patient: source, real LUAD and the three predictions, each map on its own
     1st to 99th percentile scale; r = correlation with the real LUAD map

Scatter layers with thousands of points are rasterised (600 dpi); text and axes stay vector.

Input   source_data/lung/{a_population_dpcc.csv, b_celltype_dpcc.csv, b_celltype_tests.csv, c_maps_P3.npz,
        c_gene_spatial_pcc_P3.csv, k_patient_composition.csv, k_patient_composition_jsd.csv}
Output  panels/Figure6/{fig6b_population_dpcc, fig6c_celltype_dpcc, fig6d_composition, fig6e_maps}.{svg,pdf,png}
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
from page_style import stars, page_title                         # stars and panel titles

ps.setup(); MM = ps.MM; S = str(SRC / 'lung'); OUT = str(out('Figure6', 'x').parent); SUP = OUT
TR = {'P1': 'AAH→LUAD', 'P3': 'AIS→LUAD', 'P10': 'MIA→LUAD'}
TRN = {'AAH->LUAD': 'AAH→LUAD', 'AIS->LUAD': 'AIS→LUAD'}
MODELS = ['Linear sc', 'DEVO no-spatial', 'DEVO spatial']                       # baseline: Linear sc
SHORT = {'Copy source': 'Copy\nsource', 'Linear sc': 'Linear sc', 'LR': 'Linear\nregression', 'DEVO no-spatial': 'Devo\nno spatial', 'DEVO spatial': 'Devo\nspatial'}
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


# ── B: population DEG Δ-PCC per held-out transition ────────────────────────
pop = pd.read_csv(f'{S}/a_population_dpcc.csv'); V = {k: pop[pop.model == k].set_index('patient').pcc for k in MODELS}
fig, ax = plt.subplots(figsize=(44 * MM, 42 * MM)); bars(ax, MODELS, V)
for p in ['P1', 'P3']:
    ax.plot(range(3), [V[k][p] for k in MODELS], color=ps.PASTEL['neutral_mid'], lw=0.5, zorder=2)
    ax.scatter(range(3), [V[k][p] for k in MODELS], marker=MARK[p], s=9, facecolor='white', edgecolor=ps.PASTEL['neutral_dark'], lw=0.6, zorder=3, label=TR[p])
ax.axhline(0, color=ps.PASTEL['neutral_mid'], lw=0.4); ax.set_ylim(-0.45, 0.8); ax.set_yticks([-0.25, 0, 0.25, 0.5, 0.75]); ax.set_ylabel('Population DEG Δ-PCC'); ax.legend(loc='upper left', bbox_to_anchor=(0, 1.08), handletextpad=0.2, borderaxespad=0)
page_title(fig, 'Population change')
ps.save(fig, f'{OUT}/fig6b_population_dpcc')

# ── C: per-cell-type DEG Δ-PCC, paired over 12 (transition, cell type) groups ──
ct = pd.read_csv(f'{S}/b_celltype_dpcc.csv'); T = pd.read_csv(f'{S}/b_celltype_tests.csv').set_index(['a', 'b'])
piv = ct.pivot_table(index=['transition', 'celltype'], columns='model', values='pcc')
fig, ax = plt.subplots(figsize=(44 * MM, 42 * MM)); ps.violins(ax, MODELS, {k: piv[k] for k in MODELS}, SHORT)
t1, t2 = T.loc[('DEVO spatial', 'DEVO no-spatial')], T.loc[('DEVO spatial', 'Linear sc')]
bracket(ax, 1, 2, 0.98, stars(t1.p_wilcoxon)); bracket(ax, 0, 2, 1.10, stars(t2.p_wilcoxon))
ax.axhline(0, color=ps.PASTEL['neutral_mid'], lw=0.4); ax.set_ylim(-0.55, 1.0); ax.set_yticks([-0.5, -0.25, 0, 0.25, 0.5, 0.75, 1.0]); ax.set_ylabel('Per-cell-type DEG Δ-PCC')
page_title(fig, 'Cell-type change')
ps.save(fig, f'{OUT}/fig6c_celltype_dpcc')

# ── E: three genes with different spatial patterns, smoothed spot maps (held-out AIS→LUAD patient) ──
Z = np.load(f'{S}/c_maps_P3.npz', allow_pickle=True); G = pd.read_csv(f'{S}/c_gene_spatial_pcc_P3.csv').set_index('gene')
xy = Z['xy']; xy = (xy - xy.min(0)); ar = np.ptp(xy[:, 1]) / np.ptp(xy[:, 0])
COLS = [('source', 'AIS\n(source)', None), ('real', 'LUAD\n(real)', None), ('DEVO_spatial', 'Devo\nspatial', 'DEVO spatial'),
        ('DEVO_no_spatial', 'Devo\nno spatial', 'DEVO no-spatial'), ('Linear_sc', 'Linear sc', 'Linear sc')]
w = 24; fig, axs = plt.subplots(3, 5, figsize=(5 * w * MM + 8 * MM, 3 * w * ar * MM + 6 * MM), gridspec_kw=dict(wspace=0.06, hspace=0.22))
for r, g in enumerate(Z['genes']):
    for c, (key, title, mk) in enumerate(COLS):
        ax = axs[r, c]; v = Z[key][:, r]; o = np.argsort(v); lo, hi = np.percentile(v, [1, 99])     # each map its own range: pattern, not amplitude
        sc = ax.scatter(xy[o, 0], -xy[o, 1], c=v[o], s=0.6, lw=0, cmap=ps.EXPR, vmin=lo, vmax=hi, rasterized=True)
        ax.set_aspect('equal'); ax.set_xticks([]); ax.set_yticks([]); [s.set_visible(False) for s in ax.spines.values()]
        if r == 0: ax.set_title(title, fontsize=ps.FS['label'], pad=2)
        if c == 0: ax.set_ylabel(g, fontsize=ps.FS['label'], style='italic', labelpad=2)
        if mk: ax.text(0.5, -0.03, f'r = {G.loc[g, "smooth|" + mk]:.2f}', transform=ax.transAxes, fontsize=ps.FS['annot'], va='top', ha='center')
    cb = fig.colorbar(sc, ax=axs[r, :].tolist(), fraction=0.012, pad=0.01, aspect=12); cb.set_ticks([lo, hi]); cb.set_ticklabels(['low', 'high'])
    cb.outline.set_linewidth(0.4); cb.ax.tick_params(labelsize=ps.FS['annot'], length=1.5, width=0.4)
page_title(fig, 'Spatial LUAD expression: held-out AIS patient')
ps.save(fig, f'{OUT}/fig6e_maps')

# ── D: LUAD cell-type composition predicted for each held-out patient against the real paired LUAD spots ──
GP = ['P1', 'P3']
KC = pd.read_csv(f'{S}/k_patient_composition.csv'); KJ = pd.read_csv(f'{S}/k_patient_composition_jsd.csv').set_index(['patient', 'set'])
KS = [('Real LUAD', 'Real'), ('DEVO spatial', 'Devo spatial'), ('DEVO no-spatial', 'Devo no spatial'), ('Linear sc', 'Linear sc'), ('Copy source', 'Copy source')]
kt = [c for c in ps.CELLTYPE if c in set(KC.celltype)]
fig, ax = plt.subplots(figsize=(92 * MM, 44 * MM)); x = 0; xt, xl, heads = [], [], []
for p in GP:
    x0 = x
    for k, lab in KS:
        f = KC[(KC.patient == p) & (KC.set == k)].set_index('celltype').fraction; b = 0
        for c in kt:
            v = f.get(c, 0.0)
            if v > 0: ax.bar(x, v, 0.78, bottom=b, color=ps.CELLTYPE[c], edgecolor='white', lw=0.25); b += v
        if k == 'Real LUAD': ax.bar(x, 1, 0.78, fill=False, edgecolor=ps.PASTEL['neutral_dark'], lw=0.7)
        else: ax.text(x, 1.02, f"{KJ.loc[(p, k), 'jsd']:.2f}", ha='center', va='bottom', fontsize=ps.FS['annot'])
        xt.append(x); xl.append(lab); x += 1
    heads.append(((x0 + x - 1) / 2, TR[p])); x += 0.8
ax.set_xticks(xt); ax.set_xticklabels(xl, rotation=35, ha='right', rotation_mode='anchor'); ax.tick_params(axis='x', length=0, pad=2)
for xc, t in heads: ax.text(xc, 1.13, t, ha='center', va='bottom', fontsize=ps.FS['label'])
ax.text(-0.75, 1.02, 'JSD', ha='right', va='bottom', fontsize=ps.FS['annot'])
ax.set_xlim(-0.6, x - 1.2); ax.set_ylim(0, 1); ax.set_yticks([0, 0.5, 1]); ax.set_ylabel('Fraction of LUAD spots'); ax.spines['bottom'].set_visible(False)
ax.legend([plt.Rectangle((0, 0), 1, 1, fc=ps.CELLTYPE[c], ec='none') for c in kt], [ps.ctname(c) for c in kt], title='LUAD cell type',
          title_fontsize=ps.FS['legend'], loc='upper left', bbox_to_anchor=(1.0, 1.08), handlelength=0.9, labelspacing=0.2, ncol=1)
page_title(fig, 'Predicted LUAD composition')
ps.save(fig, f'{OUT}/fig6d_composition')

for f in sorted(os.listdir(OUT)):
    if f.startswith('fig6') and f.endswith('.svg'): print(f, 'fonts (pt):', ps.check_fonts(f'{OUT}/{f}'))
