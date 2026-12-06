"""Figure S14B: age-slope agreement per cell type x region group.

For each group of the two long rollouts, the Pearson r over the 50 age genes between the predicted and the real slope of expression
against age. Brackets give the number of groups won by Devo spatial and the two-sided Wilcoxon signed-rank P from ef_tests.csv.

Input   source_data/aging/{meta.json, f_slope_agreement.csv, ef_tests.csv}
Output  panels/FigureS14/figS14b_slope_agreement.{svg,pdf,png}
"""
import os, sys, json
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))               # code/
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'aging'))     # paperstyle.py, page_style.py
from common.paths import SRC, out
import numpy as np, pandas as pd
import matplotlib.pyplot as plt
import paperstyle as ps

ps.setup(); MM = ps.MM; S = str(SRC / 'aging'); OUT = str(out('FigureS14', 'x').parent)
MODELS = ['Linear sc', 'DEVO no-spatial', 'DEVO spatial']                       # baseline: Linear sc
SHORT = {'Linear sc': 'Linear sc', 'LR': 'Linear\nregression', 'DEVO no-spatial': 'DEVO\nno spatial', 'DEVO spatial': 'DEVO\nspatial'}
META = json.load(open(f'{S}/meta.json')); HELD = set(META['held']); AGE = META['ages']
fp = lambda p: f'P = {p:.1g}' if p >= 1e-3 else (f'P = {p:.0e}'.replace('e-0', 'e-') if p >= 1e-300 else 'P < 1e-300')
nn_ = lambda s: s.replace(' in ', ', ').replace('_', ' ')                     # 'Astrocyte in CC/ACO' -> 'Astrocyte, CC/ACO'


def bracket(ax, x0, x1, y, txt, h=0.012):
    ax.plot([x0, x0, x1, x1], [y - h, y, y, y - h], color='k', lw=0.5, clip_on=False)
    ax.text((x0 + x1) / 2, y + h * 0.6, txt, ha='center', va='bottom', fontsize=ps.FS['annot'])


T2 = pd.read_csv(f'{S}/ef_tests.csv')

# ── direction of aging: Pearson r over the 50 age genes between predicted and real age slopes, per (rollout, group) ──
F = pd.read_csv(f'{S}/f_slope_agreement.csv', dtype={'start': str}); Wf = F.pivot_table(index=['start', 'niche'], columns='model', values='slope_r')
fig, ax = plt.subplots(figsize=(50 * MM, 46 * MM)); ps.violins(ax, MODELS, {k: Wf[k] for k in MODELS}, SHORT)
tt = T2[T2.metric == 'slope_r'].set_index('b')
bracket(ax, 1, 2, 1.04, f"{int(tt.loc['DEVO no-spatial', 'wins'])}/{int(tt.loc['DEVO no-spatial', 'n'])}, {fp(tt.loc['DEVO no-spatial', 'p'])}", h=0.02)
bracket(ax, 0, 2, 1.17, f"{int(tt.loc['Linear sc', 'wins'])}/{int(tt.loc['Linear sc', 'n'])}, {fp(tt.loc['Linear sc', 'p'])}", h=0.02)
ax.set_ylim(-0.6, 1.1); ax.set_yticks([-0.5, -0.25, 0, 0.25, 0.5, 0.75, 1.0]); ax.axhline(0, color=ps.PASTEL['neutral_mid'], lw=0.4)
ax.set_ylabel('Age-slope agreement\n(r over age genes)')
ps.save(fig, f'{OUT}/figS14b_slope_agreement')
