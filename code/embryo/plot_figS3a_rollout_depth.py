#!/usr/bin/env python
"""Figure S3A: accuracy of Devo at the six held-out mouse stages, one-step prediction against rollout.

One step = prediction from the real preceding stage. Rollout = prediction from E3.5 through every stage of
the chain, which reaches the held-out stages after 2, 6, 10, 12, 13 and 18 steps. Left: Pearson correlation
of the predicted change within cell types. Right: Pearson correlation of the expression profile. Lines show
the mean and bands the s.e.m. over three training seeds. The stages are evenly spaced on the x axis.
The one-step value of the left panel does not exist at E5.25: no cell type has at least 30 real cells at the
preceding stage E4.5.

Input   source_data/embryo/s3_values_latent_horizon.csv   one row per (method, metric, held-out stage, seed)
Outputs panels/FigureS3/S3A_rollout_depth.pdf, panels/FigureS3/S3A_plotted_values.csv
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import style  # noqa: F401  (sets the matplotlib defaults)
from common.paths import SRC, out

import numpy as np
import pandas as pd
import matplotlib as mpl
import matplotlib.pyplot as plt

mpl.rcParams["font.size"] = 9
mpl.rcParams["axes.spines.top"] = False; mpl.rcParams["axes.spines.right"] = False

C_ONE, C_ROLL = '#8C8C8C', '#2865FF'
# the stages of the mouse chain; the index of a stage is its rollout depth from E3.5
CHAIN = ['E3.5', 'E4.5', 'E5.25', 'E5.5', 'E6.25', 'E6.5', 'E6.75', 'E7.0', 'E7.25', 'E7.5', 'E7.75', 'E8.0',
         'E8.25', 'E8.5a', 'E9.5', 'E10.5', 'E11.5', 'E12.5', 'E13.5']
STEP = {s: i for i, s in enumerate(CHAIN)}

V = pd.read_csv(SRC / 'embryo' / 's3_values_latent_horizon.csv')


def series(method, metric):
    """Stages, depths, mean and s.e.m. over the three seeds."""
    d = V[(V.method == method) & (V.metric == metric)]
    tg = sorted(d.target.unique(), key=lambda x: STEP[x])
    vals = [d[d.target == t].value.values for t in tg]
    assert all(len(v) == 3 for v in vals), (method, metric, [len(v) for v in vals])
    return (tg, np.array([STEP[t] for t in tg]), np.array([v.mean() for v in vals]),
            np.array([v.std(ddof=1) / np.sqrt(3) for v in vals]))


HELD = sorted(V.target.unique(), key=lambda t: STEP[t]); POS = {t: i for i, t in enumerate(HELD)}
print('held-out stages and depths:', [(t, STEP[t]) for t in HELD])
fig, axs = plt.subplots(1, 2, figsize=(4.4, 1.75), gridspec_kw=dict(wspace=0.5)); rows = []
for ax, (metric, yl) in zip(axs, [('perCT_delta', 'Change within cell types\n(Pearson r)'),
                                  ('pearson', 'Expression profile\n(Pearson r)')]):
    for method, c, lab in [('one-step', C_ONE, 'One step'), ('rollout', C_ROLL, 'Rollout')]:
        tg, dep, m, e = series(method, metric); x = np.array([POS[t] for t in tg])
        ax.fill_between(x, m - e, m + e, color=c, alpha=0.25, lw=0); ax.plot(x, m, 'o-', color=c, lw=1.2, ms=3, label=lab)
        rows += [dict(panel='A', metric=metric, method=method, stage=t, depth=int(d), mean=a, sem=b)
                 for t, d, a, b in zip(tg, dep, m, e)]
    ax.set_ylabel(yl); ax.set_xticks(range(len(HELD))); ax.set_xticklabels(HELD, rotation=90)
    ax.set_xlim(-0.4, len(HELD) - 0.6); ax.locator_params(axis='y', nbins=3)
axs[0].set_xlabel('Held-out stage'); axs[1].set_xlabel('Held-out stage')
axs[1].legend(frameon=False, fontsize=8, loc='lower left', handlelength=1.2)
pdf = out('FigureS3', 'S3A_rollout_depth.pdf')
fig.savefig(pdf, transparent=True, dpi=300, bbox_inches='tight')
pd.DataFrame(rows).to_csv(out('FigureS3', 'S3A_plotted_values.csv'), index=False)
print('saved', pdf)
