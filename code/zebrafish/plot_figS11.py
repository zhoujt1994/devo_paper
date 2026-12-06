#!/usr/bin/env python
"""Figure S11, panels A, B, C, E, F, G, H and I: held-out designs and further evaluations of the zebrafish knockout benchmark.
(Panel D is the left axes of fig4e_right_figS11d_knockout_effect.pdf, drawn by plot_fig4ef_knockout_effect.py.)

  a  designs       the four held-out designs, one grid of knockout x stage combinations per design
  b  edist         energy distance of generated cells, test 2_H1xS2 (held-out knockout x stage, from 18-hpf control cells).
                   Left axes (to the measured cells) = panel B; the right axes (to the source cells) are not in the figure.
  c  rollout       knockout effect of Devo with rollout against the single-step prediction, test 2_H1xS2
  e  edist_later   as b for test 7_H4xS2 (later stages of knockouts present in training up to 24 hpf). Left axes = panel E.
  f  source        knockout effect of Devo predicted from knockout cells at 24 hpf (test 6_H4xS3) against the prediction
                   from 18-hpf control cells (test 7_H4xS2)
  g  unseen_ko     knockout effect for knockouts held out at every stage (test 3_H2xS1). Left axes = panel G; the right axes
                   (one group per knockout) are not in the figure.
  h  unseen_stage  knockout effect for the conditions held out at 48 hpf, predicted from the same knockout at 36 hpf
                   (test 4_H3xS3); the held-out control condition is excluded, so n = 14. Copying the source cells is here the
                   Copy Stage baseline.
  i  pretrained    knockout effect of Devo initialized from the embryo-pretrained model against random initialization

Energy distance = column `edist_ctrlpca` (to measured target cells) and `edist_source` (to the source cells); knockout
effect = column `deg50_r`. Bars show the mean and error bars the s.e.m. over combinations; dots are drawn when n <= 10.
P values: two-sided Wilcoxon signed-rank tests, paired by combination.

Input   source_data/zebrafish/ko_deg_per_target.csv, seed_per_target.csv, edist_source.csv, fig5_a_design.csv, tests.csv
Output  panels/FigureS11/figS11<panel>_<name>.pdf and .csv

Usage   python plot_figS11.py [a b c e f g h i]     (default: all)
"""
import sys

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import wilcoxon

from zs_common import DATA, PAL, FAM, nm, ptxt, fam_of, bars, save

K = pd.read_csv(DATA / 'ko_deg_per_target.csv')
E = pd.read_csv(DATA / 'seed_per_target.csv')
TS = pd.read_csv(DATA / 'tests.csv')


def kd(t):
    return K[K.test == t].pivot_table(index='target', columns='family', values='deg50_r')


def ed(t):
    return E[E.test == t].pivot_table(index='target', columns='family', values='edist_ctrlpca')


_ES = None


def es(t):
    """Energy distance to the source cells, averaged over seeds or draws per target; column `measured` = measured target cells."""
    global _ES
    if _ES is None:
        _ES = pd.read_csv(DATA / 'edist_source.csv')
        _ES = _ES[~_ES.tag.str.contains('_roll|_es')]
        _ES['family'] = [x if x == 'measured' else fam_of(x) for x in _ES.tag]
    return _ES[_ES.test == t].pivot_table(index='target', columns='family', values='edist_source')


def ebar(ax, w, fams, title):
    """Bar = mean over combinations, error bar = s.e.m., dots when n <= 10; Wilcoxon signed-rank test against Devo."""
    rng = np.random.default_rng(0)
    top = 0
    for i, f in enumerate(fams):
        v = w[f].dropna().values
        ax.bar(i, v.mean(), yerr=v.std(ddof=1) / np.sqrt(len(v)), color=PAL[FAM[f]], width=0.7, capsize=2, error_kw=dict(lw=0.8))
        if len(v) <= 10:
            ax.scatter(i + rng.uniform(-0.18, 0.18, len(v)), v, s=7, color='k', lw=0, zorder=3, rasterized=True)
        top = max(top, v.max() if len(v) <= 10 else v.mean() + v.std(ddof=1) / np.sqrt(len(v)))
    for k, f in enumerate([f for f in fams if f in ('state', 'cellflow')]):
        x_ = w[['lat_sc', f]].dropna()
        p = wilcoxon(x_.lat_sc, x_[f]).pvalue
        y = top + 0.14 * top * (0.6 + 1.15 * k)
        i = fams.index(f)
        ax.plot([0, i], [y, y], lw=0.7, color='k')
        ax.text(i / 2, y, ptxt(p), ha='center', va='bottom', fontsize=7)
    ax.set_xticks(range(len(fams)))
    ax.set_xticklabels([nm(f) for f in fams], rotation=90)
    ax.set_ylabel('Energy distance to measured cells')
    ax.set_title(title, fontsize=9)
    ax.spines[['top', 'right']].set_visible(False)


def pair(ax, x, y, xl, yl, lim=(-0.15, 1.05)):
    ax.scatter(x, y, s=14, color=PAL['Devo'], lw=0, rasterized=True)
    ax.plot(lim, lim, lw=0.6, ls='--', color='0.5')
    ax.set_xlim(lim)
    ax.set_ylim(lim)
    ax.set_xlabel(xl)
    ax.set_ylabel(yl)
    ax.set_aspect('equal')
    ax.spines[['top', 'right']].set_visible(False)


def two(t, title, name):
    """Left: energy distance to the measured target cells. Right: to the source cells (a model that leaves the source cells
    unchanged scores about 0)."""
    fams = ['lat_sc', 'state', 'cellflow', 'identity']
    fig, axs = plt.subplots(1, 2, figsize=(4.6, 2.3))
    w1, w2 = ed(t), es(t)
    ebar(axs[0], w1, fams, 'To measured cells')
    ebar(axs[1], w2, fams + ['measured'], 'To 18-hpf source cells')
    axs[1].set_ylabel('Energy distance')
    axs[0].set_ylabel('Energy distance')
    fig.suptitle(title, fontsize=9, y=1.04)
    fig.subplots_adjust(wspace=0.5)
    save(fig, 'FigureS11', name, pd.concat({'to_target': w1[fams], 'to_source': w2[fams + ['measured']]}), index=True)


def panel_a():
    """One grid per held-out design, so that a condition held out in several designs is visible in each."""
    D = pd.read_csv(DATA / 'fig5_a_design.csv')
    conds = set(D.condition)
    kos = sorted({c.split('@')[0] for c in conds if not c.startswith('control')}, key=lambda k: (('+' in k), k))
    hs = [18, 24, 36, 48, 72]
    designs = [('1_H1xS1', 'Held-out\nknockout x stage', '#2865FF'), ('7_H4xS2', 'Later stages\nfrom early ones', '#E39B2D'),
               ('3_H2xS1', 'Unseen\nknockout', '#8E5BA8'), ('4_H3xS3', 'Unseen\nstage', '#2A9D8F')]
    fig, axs = plt.subplots(1, 4, figsize=(6.6, 4.4), sharey=True)
    rows = []
    for ax, (t, ttl, c_) in zip(axs, designs):
        held = set(TS[TS.test == t].target)
        for i, k in enumerate(['control'] + kos):
            for j, h in enumerate(hs):
                c = f'{k}@{h}'
                if c not in conds:
                    continue
                ax.scatter(j, i, s=26, color=c_ if c in held else '#D9DDE2', lw=0)
                rows.append(dict(design=t, condition=c, held_out=c in held))
        ax.set_xticks(range(5))
        ax.set_xticklabels(hs)
        ax.set_xlabel('hpf')
        ax.set_xlim(-0.6, 4.6)
        ax.set_title(ttl, fontsize=9, color=c_)
        ax.spines['top'].set_visible(True)
        ax.spines['right'].set_visible(True)
    axs[0].set_yticks(range(len(kos) + 1))
    axs[0].set_yticklabels(['control'] + kos, fontstyle='italic')
    axs[0].invert_yaxis()
    axs[-1].scatter([], [], color='#D9DDE2', s=26, label='Training')
    axs[-1].scatter([], [], color='0.3', s=26, label='Held out')
    axs[-1].legend(frameon=False, bbox_to_anchor=(1.0, 1.0), loc='upper left', fontsize=8)
    fig.subplots_adjust(wspace=0.12)
    save(fig, 'FigureS11', 'figS11a_designs', pd.DataFrame(rows))


def panel_b():
    two('2_H1xS2', 'Held-out knockout x stage, from 18-hpf controls', 'figS11b_edist')


def panel_c():
    w = kd('2_H1xS2')
    fig, ax = plt.subplots(figsize=(2.2, 2.2))
    pair(ax, w.lat_sc, w.lat_sc_roll, 'Knockout effect, single step (r)', 'Knockout effect, rollout (r)')
    save(fig, 'FigureS11', 'figS11c_rollout', w[['lat_sc', 'lat_sc_roll']], index=True)


def panel_e():
    two('7_H4xS2', 'Later stages from early ones', 'figS11e_edist_later')


def panel_f():
    a, b = kd('7_H4xS2').lat_sc, kd('6_H4xS3').lat_sc
    fig, ax = plt.subplots(figsize=(2.2, 2.2))
    pair(ax, a, b.loc[a.index], 'From 18-hpf control cells (r)', 'From 24-hpf knockout cells (r)')
    ax.set_title('Devo, single step from either source', fontsize=8)
    save(fig, 'FigureS11', 'figS11f_source', pd.DataFrame({'from_ctrl18': a, 'from_ko24': b.loc[a.index]}), index=True)


def panel_g():
    w = kd('3_H2xS1')
    fams = ['lat_sc', 'state', 'cellflow', 'mean_other_ko']
    ko = np.array([t.split('@')[0] for t in w.index])
    kos = ['cdx4', 'egr2b', 'tbxta', 'smo', 'zc4h2']
    fig, axs = plt.subplots(1, 2, figsize=(5.4, 2.3), gridspec_kw=dict(width_ratios=[1, 1.7], wspace=0.35))
    ax = axs[0]
    bars(ax, w, fams, ylabel='Knockout effect (r, 50 DEGs)')
    ax.set_title('Knockout held out\nat every stage', fontsize=9)
    ax = axs[1]
    off = np.linspace(-0.27, 0.27, len(fams))
    for i, f in enumerate(fams):
        for j, k in enumerate(kos):
            v = w.loc[ko == k, f].values
            ax.scatter(np.full(len(v), j + off[i]), v, s=9, color=PAL[FAM[f]], lw=0, alpha=0.55, rasterized=True)
            ax.plot([j + off[i] - 0.09, j + off[i] + 0.09], [v.mean()] * 2, color=PAL[FAM[f]], lw=2, label=nm(f) if j == 0 else None)
    ax.axhline(0, lw=0.6, color='k')
    ax.set_xticks(range(len(kos)))
    ax.set_xticklabels(kos, fontstyle='italic')
    ax.set_title('Per knockout (dot = stage)', fontsize=9)
    ax.set_ylabel('Knockout effect (r, 50 DEGs)')
    ax.legend(frameon=False, fontsize=7, bbox_to_anchor=(1.0, 1.0), loc='upper left')
    ax.spines[['top', 'right']].set_visible(False)
    save(fig, 'FigureS11', 'figS11g_unseen_knockout', w[fams + ['ceiling']], index=True)


def panel_h():
    # The source of this test is the same knockout at 36 hpf, so the unchanged source cells are the Copy Stage baseline.
    w = kd('4_H3xS3').rename(columns={'identity': 'nearest_stage'})
    w = w[~w.index.str.startswith('control')]      # a control condition has no knockout effect
    assert len(w) == 14, len(w)
    fig, ax = plt.subplots(figsize=(2.2, 2.3))
    bars(ax, w, ['lat_sc', 'state', 'cellflow', 'nearest_stage'], ylabel='Knockout effect (r, 50 DEGs)')
    ax.set_title('48 hpf held out,\npredicted from 36 hpf', fontsize=9)
    save(fig, 'FigureS11', 'figS11h_unseen_stage', w, index=True)
    for f in ('state', 'cellflow'):
        print(f, 'n =', len(w), 'P = %.1e' % wilcoxon(w.lat_sc, w[f]).pvalue)
    print(w[['lat_sc', 'state', 'cellflow', 'nearest_stage']].mean().round(3).to_dict())


def panel_i():
    tests = [('2_H1xS2', 'Knockout x stage,\nfrom 18 hpf'), ('7_H4xS2', 'Later stages'), ('3_H2xS1', 'Unseen knockout')]
    fig, axs = plt.subplots(1, 3, figsize=(6.3, 2.2))
    tables = {}
    for ax, (t, ti) in zip(axs, tests):
        w = kd(t)
        pair(ax, w.lat_sc, w.lat_ft, 'Random initialization (r)', 'Pretrained (r)' if ax is axs[0] else '', lim=(-0.7, 1.05))
        p = wilcoxon(w.lat_ft, w.lat_sc).pvalue
        ax.set_title(f'{ti}', fontsize=8)
        ax.text(0.97, 0.04, f'n = {len(w)}, {ptxt(p)}', transform=ax.transAxes, ha='right', fontsize=7)
        tables[t] = w[['lat_sc', 'lat_ft']]
    fig.subplots_adjust(wspace=0.45)
    save(fig, 'FigureS11', 'figS11i_pretrained', pd.concat(tables), index=True)


if __name__ == '__main__':
    for p in (sys.argv[1:] or list('abcefghi')):
        globals()[f'panel_{p}']()
