#!/usr/bin/env python
"""Organoid five-fold benchmark: checkpoint of every trained model, and the tests between training regimes.

Rows: Devo / STATE / CellFlow x {from scratch, fine-tune, zero-shot}. Values are study values (mean of the data points of a
study, from fold_summary.units), n = 20 studies.

Checkpoint rule, applied to every trained row with more than one saved checkpoint. For each of the four metrics, take the
checkpoint with the highest mean over the 20 studies. A checkpoint is within range if its mean paired difference to that best
checkpoint is at most one paired standard error. The choice of the metric is the earliest checkpoint within range. The
checkpoint of the row is the one chosen by most of the four metrics; a tie goes to the later checkpoint.

Tests: two-sided Wilcoxon signed-rank on paired study values.

Outputs (panels/FigureS9/)
  fold_grid_steps.csv        per row and metric: mean per checkpoint, paired difference to the best, within range or not
  fold_grid_studylevel.csv   the chosen checkpoint of each row, with mean, s.e.m. and n per metric
  fold_grid_tests.csv        the paired tests
The figure scripts read the copy of fold_grid_studylevel.csv in source_data/organoid_disease/.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common.paths import out

import numpy as np
import pandas as pd
from scipy import stats

from fold_summary import units

METRICS = [("onestep", "perCT"), ("onestep", "pop"), ("rollout", "perCT"), ("rollout", "pop")]
ROWS = {"Devo from scratch": ["Devo 24k", "Devo 32k", "Devo 40k"],
        "Devo fine-tune": ["Devo fine-tune 16k", "Devo fine-tune 24k", "Devo fine-tune 32k", "Devo fine-tune 40k"],
        "Devo zero-shot": ["Devo zero-shot"],
        "STATE from scratch": ["STATE scratch 24k", "STATE scratch 48k"],
        "STATE fine-tune": ["STATE fine-tune 24k", "STATE fine-tune 48k"],
        "STATE zero-shot": ["STATE zero-shot"],
        "CellFlow from scratch": ["CellFlow scratch 90k", "CellFlow scratch 180k"],
        "CellFlow fine-tune": ["CellFlow fine-tune 90k", "CellFlow fine-tune 180k"],
        "CellFlow zero-shot": ["CellFlow zero-shot"]}


def sv(meth, mode, kind):
    return units(mode, meth, kind).groupby(level="study").mean()


steps, chosen = [], {}
for row, cands in ROWS.items():
    picks = []
    for mode, kind in METRICS:
        S = pd.concat({c: sv(c, mode, kind) for c in cands}, axis=1).dropna()
        best = S.mean().idxmax()
        pick = None
        for c in cands:
            d = S[c] - S[best]
            se = d.std(ddof=1) / np.sqrt(len(d)) if c != best else 0.0
            ok = c == best or abs(d.mean()) <= se
            steps.append(dict(row=row, mode=mode, metric=kind, step=c, n=len(S), mean=S[c].mean(), best=best,
                              diff_to_best=d.mean(), se=se, ok=ok))
            if ok and pick is None:
                pick = c
        picks.append(pick)
    vc = pd.Series(picks).value_counts()
    top = vc[vc == vc.max()].index.tolist()
    chosen[row] = max(top, key=cands.index)          # tie -> later checkpoint
pd.DataFrame(steps).to_csv(out("FigureS9", "fold_grid_steps.csv"), index=False)

lv = []
for row, c in chosen.items():
    d = dict(row=row, step=c)
    for mode, kind in METRICS:
        v = sv(c, mode, kind); d[f"{mode}_{kind}"] = v.mean(); d[f"{mode}_{kind}_sem"] = v.std(ddof=1) / np.sqrt(len(v)); d[f"{mode}_{kind}_n"] = len(v)
    lv.append(d)
L = pd.DataFrame(lv); L.to_csv(out("FigureS9", "fold_grid_studylevel.csv"), index=False)

PAIRS = [("Devo fine-tune", "Devo from scratch"), ("STATE fine-tune", "STATE from scratch"), ("CellFlow fine-tune", "CellFlow from scratch"),
         ("Devo fine-tune", "STATE fine-tune"), ("Devo fine-tune", "CellFlow fine-tune"), ("STATE fine-tune", "CellFlow fine-tune"),
         ("Devo from scratch", "STATE from scratch"), ("Devo from scratch", "CellFlow from scratch"), ("STATE from scratch", "CellFlow from scratch"),
         ("Devo zero-shot", "STATE zero-shot"), ("Devo zero-shot", "CellFlow zero-shot"), ("STATE zero-shot", "CellFlow zero-shot")]
T = []
for a, b in PAIRS:
    for mode, kind in METRICS:
        j = pd.concat([sv(chosen[a], mode, kind).rename("a"), sv(chosen[b], mode, kind).rename("b")], axis=1, join="inner").dropna()
        dd = j.a - j.b
        T.append(dict(a=a, b=b, mode=mode, metric=kind, n=len(dd), a_mean=j.a.mean(), b_mean=j.b.mean(), diff=dd.mean(),
                      a_higher=int((dd > 0).sum()), p=stats.wilcoxon(dd).pvalue if len(dd) >= 6 and (dd != 0).any() else np.nan))
pd.DataFrame(T).to_csv(out("FigureS9", "fold_grid_tests.csv"), index=False)
pd.set_option("display.width", 250)
print("chosen checkpoints:", chosen)
print(L[["row", "step"] + [f"{m}_{k}" for m, k in METRICS]].round(3).to_string(index=False))
print(pd.DataFrame(T).round(4).to_string(index=False))
