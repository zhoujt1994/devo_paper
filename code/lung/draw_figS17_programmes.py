"""Figure S17E: which LUAD genes the learned niche embedding of Devo spatial explains better than the raw mean of the
neighbouring spots.

Per gene and held-out patient, delta R^2 = kNN R^2 of the real paired LUAD expression from the learned embedding minus that from the
raw niche mean (n_niche_projection_pergene.csv). Curated gene sets: tumour progression (23 genes in the gene panel) and tissue
structure (smooth muscle, immunoglobulin, macrophage; 15 genes). Left: trained network; right: the same network with random weights.
Counts = genes with delta > 0; P = two-sided Fisher's exact test of the progression against the structure counts.

Input   source_data/lung/n_niche_projection_pergene.csv
Output  panels/FigureS17/figS17e_programmes.{svg,pdf,png}; the drawn per-gene values and the tests are written to
        panels/FigureS17/q_niche_programmes_panel.csv and q_niche_programmes_tests.csv (copies are in source_data/lung/)
"""
import os, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))               # code/
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'aging'))     # paperstyle.py, page_style.py
from common.paths import SRC, out
import numpy as np, pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import fisher_exact, mannwhitneyu
import paperstyle as ps

ps.setup(); MM = ps.MM; S = str(SRC / 'lung'); OUT = str(out('FigureS17', 'x').parent)
TR = {'P1': 'AAH→LUAD', 'P3': 'AIS→LUAD'}
PROG = ['S100P', 'SLPI', 'LCN2', 'SPINK1', 'GDF15', 'CTSE', 'PSCA', 'AKR1B10', 'ANXA10', 'DUOXA2', 'NAPSA', 'CEACAM5', 'TFF3', 'TFF1', 'TFF2', 'MUC5B',
        'MUC5AC', 'AGR2', 'MUC1', 'KRT8', 'KRT16', 'CLDN4', 'MET', 'HSPA1B']
STRUCT = ['MYH11', 'TAGLN', 'ACTA2', 'CNN1', 'DES', 'LMOD1', 'PLN', 'TPM2', 'ACTG2', 'SPEG', 'SYNPO2', 'SORBS1', 'IGHA1', 'IGKC', 'MARCO']
SETS = [('Progression', PROG, ('#D99AAE', '#8A4A60')), ('Structure', STRUCT, ('#A9B8C9', '#4E6378'))]
P = pd.read_csv(f'{S}/n_niche_projection_pergene.csv'); P = P[(P.target == 'LUAD expression') & P.patient.isin(TR)]
P = P.assign(trained=P.learned - P.raw, untrained=P['random init'] - P.raw)
P['set'] = np.where(P.gene.isin(PROG), 'Progression', np.where(P.gene.isin(STRUCT), 'Structure', None)); P = P[P.set.notna()]
P[['patient', 'gene', 'set', 'learned', 'random init', 'raw', 'trained', 'untrained']].to_csv(f'{OUT}/q_niche_programmes_panel.csv', index=False)

tests = []
fig, axs = plt.subplots(1, 2, figsize=(84 * MM, 44 * MM), sharey=True, gridspec_kw=dict(wspace=0.08))
rng = np.random.RandomState(0)
for ax, key, title in [(axs[0], 'trained', 'Trained projection'), (axs[1], 'untrained', 'Untrained projection')]:
    for j, pt in enumerate(TR):
        d = P[P.patient == pt]; cnt = {}
        for k, (sname, _, (fc, ec)) in enumerate(SETS):
            v = d[d.set == sname][key].values; x = 3 * j + k
            ax.scatter(x + rng.uniform(-0.18, 0.18, len(v)), v, s=6, facecolor=fc, edgecolor=ec, lw=0.4, zorder=3)
            ax.hlines(np.median(v), x - 0.32, x + 0.32, color=ec, lw=1.0, zorder=4)
            cnt[sname] = ((v > 0).sum(), len(v))
            ax.text(x, 0.143, f'{cnt[sname][0]}/{cnt[sname][1]}', ha='center', va='bottom', fontsize=ps.FS['annot'])
        (a, na), (b, nb) = cnt['Progression'], cnt['Structure']; fp = fisher_exact([[a, na - a], [b, nb - b]])[1]
        mw = mannwhitneyu(d[d.set == 'Progression'][key], d[d.set == 'Structure'][key]).pvalue
        tests.append(dict(projection=key, patient=pt, prog_better=a, prog_n=na, struct_better=b, struct_n=nb, p_fisher=fp, p_mannwhitney=mw))
        ax.text(3 * j + 0.5, 0.161, f'P = {fp:.1g}' if fp >= 1e-3 else f'P = {fp:.0e}'.replace('e-0', 'e-'), ha='center', va='bottom', fontsize=ps.FS['annot'])
    ax.axhline(0, color=ps.PASTEL['neutral_mid'], lw=0.4, zorder=1)
    ax.set_xticks([0.5, 3.5]); ax.set_xticklabels([TR[p] for p in TR]); ax.tick_params(axis='x', length=0); ax.set_xlim(-0.7, 4.7)
    ax.set_title(title, fontsize=ps.FS['label'], pad=10)
axs[0].set_ylabel('ΔR² vs raw niche mean\n(real LUAD expression)'); axs[0].set_ylim(-0.06, 0.18); axs[0].set_yticks([-0.05, 0, 0.05, 0.1])
h = [plt.Line2D([], [], marker='o', ls='', markersize=3, markerfacecolor=fc, markeredgecolor=ec, markeredgewidth=0.4, label=f'{s} genes')
     for s, _, (fc, ec) in SETS]
axs[1].legend(handles=h, loc='upper left', bbox_to_anchor=(1.0, 1.0), handletextpad=0.2, borderaxespad=0)
ps.save(fig, f'{OUT}/figS17e_programmes'); print(ps.check_fonts(f'{OUT}/figS17e_programmes.svg'))
T = pd.DataFrame(tests); T.to_csv(f'{OUT}/q_niche_programmes_tests.csv', index=False); print(T.round(5).to_string(index=False))
print(P.groupby(['patient', 'set'])[['trained', 'untrained']].median().round(4))
