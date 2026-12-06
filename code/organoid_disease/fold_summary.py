#!/usr/bin/env python
"""Organoid five-fold benchmark: values behind Figure 3A, S9B and S9C, and the paired tests.

Reads the score tables of the 20 held-out studies (one file per study and prediction mode, written by the embryo benchmark
scorer) and defines the data points:

  per cell type   (study, target day, cell type) with at least 30 generated cells; training seeds averaged inside the data point
  population      (study, target day); training seeds averaged

One-step prediction uses the columns `delta_pearson` / `delta_pearson_pop`; rollout uses `delta_pearson_gensrc` /
`delta_pearson_pop_gensrc` (change scored against the model's own preceding output).
Linear: the per-cell-type panels use the fit per cell type and the population panels the pooled fit. One-step uses the fit on
training transitions whose endpoints lie within 15 days of the target's endpoints; rollout uses the fit on all training days.
Copy under rollout has a flat predicted change, so its undefined population correlation is set to 0.

Imported by the figure scripts for `units()`. Run as a script, it writes
  panels/Figure3/fold_summary.csv              mean, s.e.m. and n per method and group of studies
  panels/Figure3/fold_summary_paired.csv       Devo minus each other method on shared data points, Wilcoxon signed-rank
  panels/Figure3/fold_summary_studylevel.csv   the same test on one value per study (mean of its data points)

Input   source_data/organoid_disease/fold_scores/scores_{onestep,rollout}/<study>.csv
"""
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common.paths import SRC, out

import numpy as np
import pandas as pd
from scipy import stats

from organoid_folds import STUDIES

SCORES = SRC / "organoid_disease" / "fold_scores"
MIN_NGEN = 30

# model name in the score table -> method label (the trailing 1s / ro marks one-step / rollout)
PATTERNS = (
    (r"dA_f5zs_.+_s(42|1|2)_(1s|ro)", "Devo zero-shot"), (r"dA_f5zt_.+_s(42|1|2)_(1s|ro)", "Devo zero-shot (text)"),
    (r"f5stzs_s\d+_(1s|ro)", "STATE zero-shot"), (r"f5cfzs_s\d+_(1s|ro)", "CellFlow zero-shot"),
    (r"f5stscratch24000_s\d+_(1s|ro)", "STATE scratch 24k"), (r"f5stscratch48000_s\d+_(1s|ro)", "STATE scratch 48k"),
    (r"f5cfscratch90000_s\d+_(1s|ro)", "CellFlow scratch 90k"), (r"f5cfscratch180000_s\d+_(1s|ro)", "CellFlow scratch 180k"),
    (r"dA_f5lf_.+_s(42|1|2)_s0(08|16|24|32)000_(1s|ro)", None), (r"dA_f5lf_.+_s(42|1|2)_(1s|ro)", "Devo fine-tune 40k"),
    (r"f5stftlong24000_s\d+_(1s|ro)", "STATE fine-tune 24k"), (r"f5stftlong48000_s\d+_(1s|ro)", "STATE fine-tune 48k"),
    (r"f5cfftlong90000_s\d+_(1s|ro)", "CellFlow fine-tune 90k"), (r"f5cfftlong180000_s\d+_(1s|ro)", "CellFlow fine-tune 180k"))


def method(m, mode):
    m = str(m)
    mm = re.fullmatch(r"dA_f5la_.+_s(42|1|2)_s0(16|24|32)000_(1s|ro)", m)      # Devo trained on organoids from random initialization
    if mm:
        return f"Devo {mm.group(2)}k"
    if re.fullmatch(r"dA_f5la_.+_s(42|1|2)_(1s|ro)", m):
        return "Devo 40k"
    if m.startswith("f5stft1600_"):          # short fine-tunes of the embryo models (not drawn)
        return "STATE"
    if m.startswith("f5cfft6000_"):
        return "CellFlow"
    if m == "f5_copy":
        return "Copy"
    for rx, lab in PATTERNS:
        if re.fullmatch(rx, m):
            if lab is None:      # Devo fine-tune at an intermediate step: the label carries the step
                return "Devo fine-tune " + re.search(r"_s0(\d\d)000_", m).group(1).lstrip("0") + "k"
            return lab
    lin = {"onestep": ("f5_dtlinthr15ct", "f5_dtlinthr15pop"), "rollout": ("f5_dtlinct", "f5_dtlinpop")}[mode]
    if m == lin[0]:
        return "Linear (ct)"
    if m == lin[1]:
        return "Linear (pop)"
    return None


rows = []
for mode in ("onestep", "rollout"):
    for s in STUDIES:
        f = SCORES / f"scores_{mode}" / f"{s}.csv"
        assert f.exists(), f"missing {f}"
        d = pd.read_csv(f); d["study"] = s; d["mode"] = mode
        d["method"] = [method(m, mode) for m in d.model]
        rows.append(d[d.method.notna()])
D = pd.concat(rows, ignore_index=True)
COL = {"onestep": ("delta_pearson", "delta_pearson_pop"), "rollout": ("delta_pearson_gensrc", "delta_pearson_pop_gensrc")}


def units(mode, meth, kind):
    """Data points of one method. mode: onestep | rollout; kind: perCT | pop. Returns a Series indexed by study, target (, cell type)."""
    g = D[(D["mode"] == mode) & (D.method == meth)]
    cc, cp = COL[mode]
    if kind == "perCT":
        return g[g.n_gen >= MIN_NGEN].groupby(["study", "target", "cell_type"])[cc].mean().dropna()
    v = g.drop_duplicates(["study", "target", "model"]).groupby(["study", "target"])[cp].mean()
    if meth == "Copy" and mode == "rollout":
        v = v.fillna(0.0)
    return v.dropna()


def main():
    DEVO = [d for d in ("Devo 16k", "Devo 24k", "Devo 32k", "Devo 40k") if (D.method == d).any()]
    EXTRA = [x for x in ("Devo zero-shot", "Devo zero-shot (text)", "STATE zero-shot", "CellFlow zero-shot", "STATE scratch 24k", "STATE scratch 48k",
                         "CellFlow scratch 90k", "CellFlow scratch 180k",
                         "Devo fine-tune 8k", "Devo fine-tune 16k", "Devo fine-tune 24k", "Devo fine-tune 32k", "Devo fine-tune 40k",
                         "STATE fine-tune 24k", "STATE fine-tune 48k", "CellFlow fine-tune 90k", "CellFlow fine-tune 180k") if (D.method == x).any()]
    METHODS = DEVO + EXTRA + ["STATE", "CellFlow", "Linear", "Copy"]
    BASES = ("STATE", "CellFlow", "Linear", "Copy") + tuple(EXTRA)
    GROUPS = {"all 20": lambda s: True, "brain 13": lambda s: s.startswith("brain_"), "non-brain 7": lambda s: not s.startswith("brain_")}
    summ, paired, study_rows = [], [], []
    for mode in ("onestep", "rollout"):
        for kind in ("perCT", "pop"):
            U = {m: units(mode, ("Linear (ct)" if kind == "perCT" else "Linear (pop)") if m == "Linear" else m, kind) for m in METHODS}
            for gname, gf in GROUPS.items():
                for m in METHODS:
                    v = U[m][[gf(s) for s in U[m].index.get_level_values("study")]]
                    summ.append(dict(mode=mode, metric=kind, group=gname, method=m, mean=v.mean(), sem=v.std(ddof=1) / np.sqrt(len(v)) if len(v) > 1 else np.nan,
                                     n=len(v), studies=v.index.get_level_values("study").nunique()))
                for dev in DEVO:
                    for b in BASES:
                        j = pd.concat([U[dev].rename("d"), U[b].rename("b")], axis=1, join="inner").dropna()
                        j = j[[gf(s) for s in j.index.get_level_values("study")]]
                        dd = j.d - j.b
                        p = stats.wilcoxon(dd).pvalue if len(dd) >= 6 and np.any(dd != 0) else np.nan
                        paired.append(dict(mode=mode, metric=kind, group=gname, devo=dev, baseline=b, n_shared=len(dd), devo_mean=j.d.mean(), base_mean=j.b.mean(),
                                           diff=dd.mean(), sem=dd.std(ddof=1) / np.sqrt(len(dd)) if len(dd) > 1 else np.nan, frac_devo_higher=(dd > 0).mean(), wilcoxon_p=p))
            # Study-level test: one value per study (mean of its data points), paired over studies. Data points of one study share
            # target days and cell types, so the test over data points above treats correlated values as independent.
            for gname, gf in GROUPS.items():
                st = {m: U[m].groupby(level="study").mean() for m in METHODS}
                for dev in DEVO:
                    for b in BASES:
                        j = pd.concat([st[dev].rename("d"), st[b].rename("b")], axis=1, join="inner").dropna()
                        j = j[[gf(x) for x in j.index]]
                        dd = j.d - j.b
                        p = stats.wilcoxon(dd).pvalue if len(dd) >= 6 and np.any(dd != 0) else np.nan
                        study_rows.append(dict(mode=mode, metric=kind, group=gname, devo=dev, baseline=b, n_studies=len(dd), devo_mean=j.d.mean(),
                                               base_mean=j.b.mean(), diff=dd.mean(), studies_devo_higher=int((dd > 0).sum()), wilcoxon_p=p))
    S = pd.DataFrame(summ); P = pd.DataFrame(paired); ST = pd.DataFrame(study_rows)
    ST.to_csv(out("Figure3", "fold_summary_studylevel.csv"), index=False)
    S.to_csv(out("Figure3", "fold_summary.csv"), index=False); P.to_csv(out("Figure3", "fold_summary_paired.csv"), index=False)
    pd.set_option("display.width", 220); pd.set_option("display.max_rows", 300)
    print(S[S.group == "all 20"].pivot_table(index=["mode", "metric"], columns="method", values="mean").round(3)[METHODS].to_string())
    print(S[S.group == "all 20"].pivot_table(index=["mode", "metric"], columns="method", values="n")[METHODS].to_string())


if __name__ == "__main__":
    main()
