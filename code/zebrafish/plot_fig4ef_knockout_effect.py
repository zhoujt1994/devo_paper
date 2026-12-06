#!/usr/bin/env python
"""Figure 4E, Figure 4F and Figure S11D: accuracy of the predicted knockout effect at held-out knockout x stage combinations.

  trajdev   Figure 4E left. Deviation from the average trajectory of the other knockouts, test 2_H1xS2 (predicted from
            18-hpf control cells), column `traj_avg_other_plate`.
  koeffect  two axes in one file. Left axes = Figure S11D (test 1_H1xS1, predicted from control cells of the target stage);
            right axes = Figure 4E right (test 2_H1xS2, predicted from 18-hpf control cells). Column `deg50_r`.
  later     Figure 4F. Knockout effect of every held-out later-stage combination (test 7_H4xS2), one row per combination.

Both scores are Pearson correlations over the 50 genes with the largest absolute measured value on one half of the embryos,
scored against the other half. Bars show the mean and error bars the s.e.m. over combinations; dots are drawn when n <= 10.
P values: two-sided Wilcoxon signed-rank test against Devo, paired by combination.

Input   source_data/zebrafish/seed_per_target.csv     (trajectory deviation; one row per test, target, family)
        source_data/zebrafish/ko_deg_per_target.csv   (knockout effect; one row per test, target, family)
Output  panels/Figure4/fig4e_left_trajectory_deviation.pdf, fig4e_right_figS11d_knockout_effect.pdf, fig4f_later_stages.pdf,
        each with a .csv of the plotted numbers

Usage   python plot_fig4ef_knockout_effect.py [trajdev koeffect later]     (default: all three)
"""
import sys

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from zs_common import DATA, PAL, FAM, nm, bars, save


def panel_trajdev():
    P = pd.read_csv(DATA / 'seed_per_target.csv')
    P = P[(P.test == '2_H1xS2')]
    w = P.pivot(index='target', columns='family', values='traj_avg_other_plate')
    fams = ['lat_sc', 'state', 'cellflow', 'nearest_stage', 'identity']
    fig, ax = plt.subplots(figsize=(1.9, 2.6))
    bars(ax, w, fams, None, 'Deviation from average\ntrajectory (r, 50 DEGs)')
    ax.set_title('From 18-hpf controls', fontsize=9)
    save(fig, 'Figure4', 'fig4e_left_trajectory_deviation', w[fams + ['ceiling']].reset_index())


def panel_koeffect():
    P = pd.read_csv(DATA / 'ko_deg_per_target.csv')
    fams = ['lat_sc', 'state', 'cellflow', 'nearest_stage', 'identity']
    fig, axs = plt.subplots(1, 2, figsize=(3.6, 2.6), sharey=True)
    tables = []
    for ax, (t, ttl) in zip(axs, [('1_H1xS1', 'From target-stage\ncontrols'), ('2_H1xS2', 'From 18-hpf\ncontrols')]):
        w = P[P.test == t].pivot(index='target', columns='family', values='deg50_r')
        bars(ax, w, fams, None, 'Knockout effect (r, 50 DEGs)' if ax is axs[0] else '')
        ax.set_title(ttl, fontsize=9)
        tables.append(w[fams + ['ceiling']].assign(test=t).reset_index())
    save(fig, 'Figure4', 'fig4e_right_figS11d_knockout_effect', pd.concat(tables))


def panel_later():
    P = pd.read_csv(DATA / 'ko_deg_per_target.csv')
    w = P[P.test == '7_H4xS2'].pivot(index='target', columns='family', values='deg50_r')
    fams = ['lat_sc', 'state', 'cellflow', 'identity', 'last_effect']
    # Rows are grouped by knockout (ordered by the mean of Devo over the stages of the knockout); the earlier stage is on top.
    ko = pd.Series([t.split('@')[0] for t in w.index], index=w.index)
    hp = pd.Series([int(t.split('@')[1]) for t in w.index], index=w.index)
    kord = w['lat_sc'].groupby(ko).mean().sort_values(ascending=False).index
    order = [t for k in kord for t in hp[ko == k].sort_values().index][::-1]
    y = np.arange(len(order), dtype=float)
    fig, ax = plt.subplots(figsize=(2.6, 2.8))
    off = np.linspace(0.26, -0.26, len(fams))
    for k, f in enumerate(fams):
        ax.scatter(w.loc[order, f], y + off[k], s=16, color=PAL[FAM[f]], label=nm(f), lw=0, zorder=3, rasterized=True)
    ax.scatter(w.loc[order, 'ceiling'], y, marker='|', s=60, color='k', label='Replicate embryos', zorder=4)
    for i in range(1, len(order)):
        if ko[order[i]] != ko[order[i - 1]]:
            ax.axhline(i - 0.5, lw=0.5, color='0.8')
    ax.set_yticks(y)
    ax.set_yticklabels([o.replace('@', ' ') + ' hpf' for o in order], fontstyle='italic')
    ax.set_ylim(-0.5, len(order) - 0.5)
    ax.axvline(0, lw=0.6, color='k')
    ax.set_xlabel('Knockout effect (r, 50 DEGs)')
    ax.set_title('Trained up to 24 hpf,\npredicted from 18-hpf controls', fontsize=9)
    ax.legend(frameon=False, bbox_to_anchor=(1.0, 1.0), loc='upper left', fontsize=8)
    save(fig, 'Figure4', 'fig4f_later_stages', w.loc[order[::-1], fams + ['ceiling']].reset_index())


if __name__ == '__main__':
    for p in (sys.argv[1:] or ['trajdev', 'koeffect', 'later']):
        globals()[f'panel_{p}']()
