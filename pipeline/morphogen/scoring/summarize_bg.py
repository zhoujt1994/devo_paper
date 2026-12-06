#!/usr/bin/env python
"""Step 5 of methods/4a_03_morphogen_background_transfer.md. The paper uses SEEDS=42,7,13.

Inputs:  the 30 files <work>/morphogen/morph_bg/results/scores_<DIR>_fold<k>[_s<seed>].csv (step 5 of methods/4a_03_morphogen_background_transfer.md).
Outputs: <work>/morphogen/morph_bg/results/scores_all.csv and paired.csv (both stored under source_data/morphogen/morph_bg/results/), medians.csv.

Summaries for the background hold-out. Reads results/scores_<DIR>_fold<k>[_s<seed>].csv for every
seed in SEEDS (default 42). Asserts all 10 (DIR, fold) files per seed are present and that the
model-free rows agree across seeds. Writes results/medians.csv, results/paired.csv,
results/scores_all.csv. "seed-mean" = per-well mean over seeds (only when >1 seed).
"""
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1] / "lib"))
import mpaths as MP  # noqa: E402  (locations; also puts <repo>/code on sys.path)
import os

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

BG = MP.BG
R = f"{BG}/results"
SEEDS = [int(s) for s in os.environ.get("SEEDS", "42").split(",")]
DIRS = ["NGN2_to_ASCL1", "ASCL1_to_NGN2"]
DEVO = "Devo (scratch)"
OTHERS = ["STATE", "background-blind", "additive x k", "additive", "Linear", "train-mean",
          "copy control"]
ORDER = ["ceiling", DEVO, "STATE", "background-blind", "additive x k", "additive", "Linear",
         "train-mean", "copy control"]
KEY = ["direction", "fold", "cocktail", "plate"]


def suf(s):
    return "" if s == 42 else f"_s{s}"


def main():
    fs = [f"{R}/scores_{d}_fold{k}{suf(s)}.csv" for s in SEEDS for d in DIRS for k in range(5)]
    miss = [f for f in fs if not os.path.exists(f)]
    assert not miss, miss
    d = pd.concat([pd.read_csv(f) for f in fs], ignore_index=True)
    fa = pd.read_csv(f"{BG}/folds/bg_fold_assignment.csv").set_index("cocktail")
    d["FGF8"] = np.where(d.cocktail.map(fa.FGF8), "FGF8+", "FGF8-")
    models = [a for a in (DEVO, "STATE") if a in set(d.arm)]
    nul = d[~d.arm.isin(models)]
    if len(SEEDS) > 1:
        ref = nul[nul.seed == SEEDS[0]].sort_values(KEY + ["arm"])[KEY + ["arm", "resp_r2"]].reset_index(drop=True)
        for s in SEEDS[1:]:
            o = nul[nul.seed == s].sort_values(KEY + ["arm"])[KEY + ["arm", "resp_r2"]].reset_index(drop=True)
            pd.testing.assert_frame_equal(ref, o)
    d.to_csv(f"{R}/scores_all.csv", index=False)
    dd = d.assign(seed=d.seed.astype(str))
    if len(SEEDS) > 1:
        sm = (d[d.arm.isin(models)].groupby(KEY + ["arm", "FGF8"])[["resp_r2", "delta_r"]].mean()
              .reset_index().assign(seed="seed-mean"))
        one = nul[nul.seed == SEEDS[0]].assign(seed="seed-mean")
        dd = pd.concat([dd, sm, one[sm.columns]], ignore_index=True)

    med_rows, pair_rows = [], []
    for seed in dd.seed.unique():
        x0 = dd[dd.seed == seed]
        for direction in DIRS + ["both"]:
            x1 = x0 if direction == "both" else x0[x0.direction == direction]
            strata = [("all", x1), ("FGF8+", x1[x1.FGF8 == "FGF8+"]), ("FGF8-", x1[x1.FGF8 == "FGF8-"])]
            if direction != "both":
                strata += [(f"fold{k}", x1[x1.fold == k]) for k in range(5)]
            for name, g in strata:
                for arm, h in g.groupby("arm"):
                    med_rows.append(dict(seed=seed, direction=direction, subset=name, arm=arm,
                                         n_wells=len(h), resp_r2=h.resp_r2.median(),
                                         delta_r=h.delta_r.median()))
                w = g.pivot_table(index=KEY, columns="arm", values=["resp_r2", "delta_r"])
                for metric in ("resp_r2", "delta_r"):
                    for o in OTHERS:
                        if (metric, o) not in w.columns or (metric, DEVO) not in w.columns:
                            continue
                        pr = w[metric][[DEVO, o]].dropna()
                        if not len(pr):
                            continue
                        diff = pr[DEVO] - pr[o]
                        p = (wilcoxon(pr[DEVO], pr[o]).pvalue
                             if len(pr) >= 5 and (diff != 0).any() else np.nan)
                        pair_rows.append(dict(seed=seed, direction=direction, subset=name,
                                              metric=metric, other=o, n=len(pr),
                                              devo_median=pr[DEVO].median(),
                                              other_median=pr[o].median(),
                                              median_diff=diff.median(),
                                              frac_devo_higher=(diff > 0).mean(), wilcoxon_p=p))
    M = pd.DataFrame(med_rows)
    M["arm"] = pd.Categorical(M.arm, ORDER)
    M = M.sort_values(["seed", "direction", "subset", "arm"])
    M.to_csv(f"{R}/medians.csv", index=False)
    P = pd.DataFrame(pair_rows)
    P.to_csv(f"{R}/paired.csv", index=False)
    pd.set_option("display.width", 220)
    sub = M[M.subset.isin(["all", "FGF8+", "FGF8-"])]
    print(sub.pivot_table(index=["seed", "direction", "subset"], columns="arm", values="resp_r2",
                          observed=True).round(3).to_string())
    q = P[P.subset.isin(["all", "FGF8+", "FGF8-"]) & P.other.isin(["STATE", "background-blind", "additive x k"])]
    print(q.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
