#!/usr/bin/env python
"""Step 5 of methods/4a_04_morphogen_cross_validation.md.

Inputs:  the 15 files <work>/morphogen/morph_cv/results/scores_fold<k>[_s<seed>].csv (step 5 of methods/4a_04_morphogen_cross_validation.md), <work>/morphogen/morph_cv/folds/*.csv.
Outputs: <work>/morphogen/morph_cv/results/scores_all.csv and paired.csv (both stored under source_data/morphogen/morph_cv/results/), medians_by_seed.csv, medians_per_fold.csv.

Per-seed, seed-pooled and per-fold summaries of the leave-factor-set-out CV.

Reads results/scores_fold{k}[_s{seed}].csv for k=0..4 and every seed in SEEDS (default 42,7,13;
seed 42 has no suffix). Asserts every file is present, every seed scores the same 228 wells, and
the model-free rows (additive, additive x k, Linear, train-mean, copy control, ceiling) are
identical across seeds (they do not depend on the model seed).

"seed-mean" = for each well, the mean of a model's score over the seeds; nulls are seed-free.

Writes
  results/scores_all.csv            all rows (fold, seed, arm, well)
  results/medians_by_seed.csv       median resp_r2 / delta_r per (seed or 'seed-mean', stratum, arm)
  results/medians_per_fold.csv      per (fold, seed, arm) medians + per-fold mean over seeds
  results/paired.csv                Devo minus other per well: median difference, fraction of wells
                                    Devo higher, two-sided Wilcoxon, n; per seed and seed-mean,
                                    strata all / FGF8+ / FGF8- / per fold / deployed test vs train
"""
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1] / "lib"))
import mpaths as MP  # noqa: E402  (locations; also puts <repo>/code on sys.path)
import os

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

CV = MP.CV
R = f"{CV}/results"
NF = 5
SEEDS = [int(s) for s in os.environ.get("SEEDS", "42,7,13").split(",")]
DEVO = "Devo (scratch)"
MODELS = [DEVO, "STATE"]
NULLS = ["additive x k", "additive", "Linear", "train-mean", "copy control", "ceiling"]
OTHERS = ["STATE", "additive x k", "additive", "Linear", "train-mean", "copy control"]
ORDER = ["ceiling", DEVO, "STATE", "additive x k", "additive", "Linear", "train-mean",
         "copy control"]
KEY = ["fold", "cocktail", "plate"]


def suf(s):
    return "" if s == 42 else f"_s{s}"


def main():
    fs = [(k, s, f"{R}/scores_fold{k}{suf(s)}.csv") for s in SEEDS for k in range(NF)]
    miss = [f for _, _, f in fs if not os.path.exists(f)]
    assert not miss, f"missing {miss}"
    d = pd.concat([pd.read_csv(f).assign(seed=s) for _, s, f in fs], ignore_index=True)
    fa = pd.read_csv(f"{CV}/folds/fold_assignment.csv").set_index("cocktail")
    d["factor_set"] = d.cocktail.map(fa.factor_set)
    d["FGF8"] = np.where(d.factor_set.str.split("+").apply(lambda s: "FGF8" in s), "FGF8+", "FGF8-")
    d["in_deployed_train"] = d.cocktail.map(fa.in_deployed_train)
    exp = int(pd.read_csv(f"{CV}/folds/multi_wells.csv").scorable.sum())
    for s in SEEDS:
        for a in MODELS + NULLS:
            n = ((d.seed == s) & (d.arm == a)).sum()
            assert n == exp, (s, a, n, exp)
    nul = d[d.arm.isin(NULLS)].sort_values(KEY + ["arm"])
    ref = nul[nul.seed == SEEDS[0]][KEY + ["arm", "resp_r2", "delta_r"]].reset_index(drop=True)
    for s in SEEDS[1:]:
        o = nul[nul.seed == s][KEY + ["arm", "resp_r2", "delta_r"]].reset_index(drop=True)
        pd.testing.assert_frame_equal(ref, o)
    d.to_csv(f"{R}/scores_all.csv", index=False)

    # seed-mean per well for the two models; nulls taken once
    sm = (d[d.arm.isin(MODELS)].groupby(KEY + ["arm", "FGF8", "in_deployed_train"])
          [["resp_r2", "delta_r"]].mean().reset_index().assign(seed="seed-mean"))
    one = d[(d.arm.isin(NULLS)) & (d.seed == SEEDS[0])].assign(seed="seed-mean")
    sm = pd.concat([sm, one[sm.columns]], ignore_index=True)
    dd = pd.concat([d.assign(seed=d.seed.astype(str)), sm], ignore_index=True)

    def med(g, keys):
        m = g.groupby(keys + ["arm"]).agg(n_wells=("resp_r2", "size"),
                                          resp_r2=("resp_r2", "median"),
                                          delta_r=("delta_r", "median")).reset_index()
        m["arm"] = pd.Categorical(m.arm, ORDER)
        return m.sort_values(keys + ["arm"])

    mb = pd.concat([med(dd.assign(stratum="all"), ["seed", "stratum"]),
                    med(dd.rename(columns={"FGF8": "stratum"}), ["seed", "stratum"])])
    mb.to_csv(f"{R}/medians_by_seed.csv", index=False)

    pf = med(d.assign(seed=d.seed.astype(str)), ["fold", "seed"])
    pfm = (pf.groupby(["fold", "arm"], observed=True)[["resp_r2", "delta_r"]].mean()
           .reset_index().assign(seed="mean-over-seeds-of-fold-medians"))
    pd.concat([pf, pfm], ignore_index=True).to_csv(f"{R}/medians_per_fold.csv", index=False)

    rows = []
    for seed in [str(s) for s in SEEDS] + ["seed-mean"]:
        x = dd[dd.seed == seed]
        groups = [("all", x), ("FGF8+", x[x.FGF8 == "FGF8+"]), ("FGF8-", x[x.FGF8 == "FGF8-"]),
                  ("deployed_test_cocktails", x[~x.in_deployed_train]),
                  ("deployed_train_cocktails", x[x.in_deployed_train])]
        groups += [(f"fold{k}", x[x.fold == k]) for k in range(NF)]
        for name, g in groups:
            w = g.pivot_table(index=KEY, columns="arm", values=["resp_r2", "delta_r"])
            for metric in ("resp_r2", "delta_r"):
                for o in OTHERS:
                    if (metric, o) not in w.columns:
                        continue
                    pr = w[metric][[DEVO, o]].dropna()
                    if len(pr) == 0:
                        continue
                    diff = pr[DEVO] - pr[o]
                    p = (wilcoxon(pr[DEVO], pr[o]).pvalue
                         if len(pr) >= 5 and (diff != 0).any() else np.nan)
                    rows.append(dict(seed=seed, subset=name, metric=metric, other=o, n=len(pr),
                                     devo_median=pr[DEVO].median(), other_median=pr[o].median(),
                                     median_diff=diff.median(),
                                     frac_devo_higher=(diff > 0).mean(), wilcoxon_p=p))
    P = pd.DataFrame(rows)
    P.to_csv(f"{R}/paired.csv", index=False)

    pd.set_option("display.width", 220)
    print(mb[mb.arm.isin([DEVO, "STATE", "additive x k", "additive", "Linear", "ceiling"])]
          .pivot_table(index=["stratum", "arm"], columns="seed", values="resp_r2", observed=True)
          .round(3).to_string())
    q = P[P.other.isin(["STATE", "additive x k"]) & P.subset.isin(["all", "FGF8+", "FGF8-"])]
    print(q.round(4).to_string(index=False))
    print(pfm.pivot(index="arm", columns="fold", values="resp_r2").round(3).to_string())


if __name__ == "__main__":
    main()
