"""Shared helpers of the zebrafish knockout panels (Figure 4D-I, Figures S11 and S12): palette, display names, bar plot, saving.

Score tables carry one row per (test, target, family). A family is a model or a baseline:
  lat_sc          Devo, latent space, trained from random initialization (single-step prediction)
  lat_sc_roll     the same model with rollout through the intermediate stages
  lat_ft          Devo initialized from the embryo-pretrained model
  state, cellflow STATE and CellFlow
  identity        the source cells unchanged
  nearest_stage   measured cells of the same knockout at its nearest training stage
  mean_other_ko   target-stage control plus the mean effect of the training knockouts
  last_effect     target-stage control plus the effect of the knockout at its last training stage
  ceiling         one half of the measured embryos scored against the other half
Values of Devo, STATE and CellFlow in the score tables are already means over three training seeds.

Tests (held-out designs; `splits_v3_tests` lists the targets of each):
  1_H1xS1  held-out knockout x stage, predicted from control cells of the target stage
  2_H1xS2  held-out knockout x stage, predicted from 18-hpf control cells
  3_H2xS1  knockout held out at every stage, predicted from control cells of the target stage
  4_H3xS3  48 hpf held out, predicted from the same condition at 36 hpf
  6_H4xS3  later stages held out, predicted from the same knockout at 24 hpf
  7_H4xS2  later stages held out, predicted from 18-hpf control cells
"""
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import style  # noqa: F401  (sets the matplotlib defaults)
from common.paths import SRC, out

import numpy as np
import matplotlib as mpl
import matplotlib.pyplot as plt
from scipy.stats import wilcoxon

mpl.rcParams['font.sans-serif'] = 'Helvetica'
mpl.rcParams['font.size'] = 9
mpl.rcParams['axes.spines.top'] = False
mpl.rcParams['axes.spines.right'] = False

DATA = SRC / 'zebrafish'

PAL = {'Devo': '#2865FF', 'STATE': '#c44e52', 'CellFlow': '#4c78a8', 'Nearest stage': '#8C8C8C', 'Copy source': '#C9C9C9',
       'Mean other KO': '#777070', 'Last effect': '#4D4D4D', 'Measured cells': '#222222'}
FAM = {'lat_sc': 'Devo', 'state': 'STATE', 'cellflow': 'CellFlow', 'nearest_stage': 'Nearest stage', 'identity': 'Copy source',
       'mean_other_ko': 'Mean other KO', 'last_effect': 'Last effect', 'measured': 'Measured cells'}
# Names shown in the figures. Source Ctrl = the source control cells unchanged; Copy Stage = cells of the same knockout at the nearest
# training stage; Perturb Mean = mean effect of the other knockouts; Copy Effect = target-stage control plus the knockout effect of the
# last training stage.
NAME = {'Copy source': 'Source Ctrl', 'Last effect': 'Copy Effect', 'Mean other KO': 'Perturb Mean', 'Nearest stage': 'Copy Stage'}


def nm(f):
    return NAME.get(FAM[f], FAM[f])


def ptxt(p):
    """Exact P value in scientific notation."""
    return f'P = {p:.1e}'


def fam_of(tag):
    """Family of a prediction tag: the run prefix, the seed suffix and the draw suffix are removed."""
    m = tag.split('_', 3)[3] if tag.startswith('z') else tag
    m = re.sub(r'_s[12](?=$|_)', '', m)
    return re.sub(r'_d\d$', '', m)


def save(fig, figure, name, df=None, index=False):
    """Write panels/<figure>/<name>.pdf and, if a table is given, the plotted numbers as <name>.csv."""
    pdf = out(figure, f'{name}.pdf')
    fig.savefig(pdf, transparent=True, dpi=300, bbox_inches='tight')
    plt.close(fig)
    if df is not None:
        df.to_csv(out(figure, f'{name}.csv'), index=index)
    print('saved', pdf)


def bars(ax, w, fams, ceiling=None, ylabel='', pairs_vs='lat_sc'):
    """Bar = mean over combinations, error bar = s.e.m., dots = combinations (drawn when n <= 10).
    Brackets: two-sided Wilcoxon signed-rank test of STATE and of CellFlow against Devo, paired by combination."""
    rng = np.random.default_rng(0)
    x = np.arange(len(fams))
    for i, f in enumerate(fams):
        v = w[f].dropna().values
        ax.bar(i, v.mean(), yerr=v.std(ddof=1) / np.sqrt(len(v)), color=PAL[FAM[f]], width=0.7, capsize=2,
               error_kw=dict(lw=0.8), zorder=1)
        if len(v) <= 10:
            ax.scatter(i + rng.uniform(-0.18, 0.18, len(v)), v, s=7, color='k', lw=0, zorder=3, rasterized=True)
    if ceiling is not None:
        ax.axhline(ceiling, ls='--', lw=0.8, color='0.4')
        ax.text(len(fams) - 0.5, ceiling, 'replicate embryos', ha='right', va='bottom', fontsize=7, color='0.4')
    ymax = max(np.nanmax((w[fams].mean() + w[fams].sem()).values), ceiling or 0)
    k = 0
    for i, f in enumerate(fams):
        if f == pairs_vs or f not in ('state', 'cellflow'):
            continue
        x_ = w[[pairs_vs, f]].dropna()
        p = wilcoxon(x_[pairs_vs], x_[f]).pvalue
        y = ymax + 0.08 + 0.12 * k
        k += 1
        ax.plot([0, i], [y, y], lw=0.7, color='k')
        ax.text(i / 2, y, ptxt(p), ha='center', va='bottom', fontsize=7)
    ax.set_xticks(x)
    ax.set_xticklabels([nm(f) for f in fams], rotation=90)
    ax.set_ylabel(ylabel)
    ax.axhline(0, lw=0.6, color='k')
