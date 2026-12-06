#!/usr/bin/env python
"""Step 8 of methods/4a_02_morphogen_heldout_combinations.md: medians per run and class on the deployed split, and paired tests per well
(random against OT pairing, gene against latent space, and against the runs of the first launcher).

Inputs:  <work>/morphogen/ot_pairing/morph/results/scores_deployed.csv (step 8 of methods/4a_02_morphogen_heldout_combinations.md).
Outputs: <work>/morphogen/ot_pairing/morph/results/medians.csv (stored as source_data/morphogen/ot_pairing/morph/results/medians.csv)
         and paired.csv.
"""
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1] / "lib"))
import mpaths as MP  # noqa: E402  (locations; also puts <repo>/code on sys.path)
import numpy as np, pandas as pd
from scipy.stats import wilcoxon, binomtest
H = MP.OTM
d = pd.read_csv(f"{H}/results/scores_deployed.csv")
dv = d[d.run != "nulls"].copy()
seeds = sorted({int(r.split("_s")[-1]) for r in dv.run if r.startswith(("random_", "ot_", "lat_"))})
# seed-mean runs
for arm in ("random", "ot", "lat_random", "lat_ot"):
    rr = [f"{arm}_s{s}" for s in seeds if f"{arm}_s{s}" in set(dv.run)]
    if len(rr) > 1:
        m = dv[dv.run.isin(rr)].groupby(["cocktail", "plate", "class"], as_index=False)[["resp_r2", "delta_r"]].mean()
        m["run"] = f"{arm}_seedmean"; dv = pd.concat([dv, m], ignore_index=True)
med = []
for run, g in dv.groupby("run"):
    for cl, gg in [("all", g), ("new_set", g[g["class"] == "new_set"]), ("known_set", g[g["class"] == "known_set"])]:
        med.append(dict(run=run, cls=cl, n=len(gg), resp_r2=gg.resp_r2.median(), delta_r=gg.delta_r.median()))
nul = d[d.run == "nulls"]
for arm, g in nul.groupby("arm"):
    for cl, gg in [("all", g), ("new_set", g[g["class"] == "new_set"]), ("known_set", g[g["class"] == "known_set"])]:
        med.append(dict(run=f"null:{arm}", cls=cl, n=len(gg), resp_r2=gg.resp_r2.median(), delta_r=gg.delta_r.median()))
med = pd.DataFrame(med); med.to_csv(f"{H}/results/medians.csv", index=False)
pairs = [(f"ot_s{s}", f"random_s{s}") for s in seeds] + [("ot_seedmean", "random_seedmean")]
pairs += [(f"lat_ot_s{s}", f"lat_random_s{s}") for s in seeds] + [("lat_ot_seedmean", "lat_random_seedmean")]
pairs += [(f"lat_random_s{s}", f"random_s{s}") for s in seeds] + [("lat_random_seedmean", "random_seedmean")]
pairs += [(f"lat_ot_s{s}", f"ot_s{s}") for s in seeds] + [("lat_ot_seedmean", "ot_seedmean")]
pairs += [(f"random_s{s}", f"earlier_run_s{s}") for s in seeds]   # own random vs the original
out = []
key = ["cocktail", "plate"]
for a, b in pairs:
    if a not in set(dv.run) or b not in set(dv.run):
        continue
    A = dv[dv.run == a].set_index(key); B = dv[dv.run == b].set_index(key).loc[A.index]
    for cl in ("all", "new_set", "known_set"):
        m = np.ones(len(A), bool) if cl == "all" else (A["class"] == cl).to_numpy()
        for met in ("resp_r2", "delta_r"):
            x = (A[met] - B[met]).to_numpy()[m]; x = x[np.isfinite(x)]
            out.append(dict(a=a, b=b, cls=cl, metric=met, n=len(x), median_diff=np.median(x),
                            mean_diff=x.mean(), frac_a_higher=(x > 0).mean(),
                            wilcoxon_p=wilcoxon(x).pvalue if len(x) > 5 else np.nan,
                            sign_p=binomtest(int((x > 0).sum()), int((x != 0).sum())).pvalue))
P = pd.DataFrame(out); P.to_csv(f"{H}/results/paired.csv", index=False)
pd.set_option("display.width", 200)
print(med.pivot_table(index="run", columns="cls", values=["resp_r2", "delta_r"]).round(3).to_string())
print(P.round(4).to_string())
