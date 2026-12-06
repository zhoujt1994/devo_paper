#!/usr/bin/env python
"""Step 6 of methods/4a_06_morphogen_heldout_dose.md.

Inputs:  <work>/morphogen/morph_dose/results/scores_{ra100,shh150,shh500}.csv (step 6 of methods/4a_06_morphogen_heldout_dose.md).
Outputs: <work>/morphogen/morph_dose/results/medians.csv and paired.csv (both stored under source_data/morphogen/morph_dose/results/).

morph_dose summary: medians and paired tests per case and pooled, split by background.
Reads results/scores_<tag>.csv (score_case.py). Devo 'seed-mean' = each well's score averaged over seeds 42/7/13
first, then median / paired test over wells (morph_cv convention). Primary Devo input = variant 'cont'
(pre-declared before any result: the trained part of the condition vector only); 'table' and 'soft' are reported.
Writes results/medians.csv, results/paired.csv.
"""
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1] / "lib"))
import mpaths as MP  # noqa: E402  (locations; also puts <repo>/code on sys.path)
import sys, os
sys.dont_write_bytecode = True
import numpy as np, pandas as pd
from scipy.stats import wilcoxon
MD = MP.DOSE
TAGS = os.environ.get("TAGS", "shh150,ra100,shh500").split(",")
d = pd.concat([pd.read_csv(f"{MD}/results/scores_{t}.csv") for t in TAGS], ignore_index=True)
d["well"] = d.case + "|" + d.cocktail + "|" + d.plate
nf = {r.cocktail: r.n_factors for t in TAGS for r in pd.read_csv(f"{MD}/results/wells_{t}.csv").itertuples()}
d["kind"] = np.where(d.cocktail.map(nf) == 1, "single", "multi")
# method table: one row per (method, well)
M = []
for (rec, v), g in d[d.model == "Devo"].groupby(["recipe", "variant"]):
    for s, gs in g.groupby("seed"):
        M.append(gs.assign(method=f"Devo {rec} {v} s{s}"))
    sm = g.groupby(["case", "well", "cocktail", "plate", "background", "kind"], as_index=False)[["resp_r2", "delta_r"]].mean()
    assert (g.groupby("well").seed.nunique() == 3).all(), f"Devo {rec} {v}: not 3 seeds per well"
    M.append(sm.assign(method=f"Devo {rec} {v} seed-mean"))
M.append(d[d.model == "STATE"].assign(method=lambda x: x.arm))
M.append(d[d.model == "baseline"].assign(method=lambda x: x.arm))
M = pd.concat(M, ignore_index=True)[["method", "case", "well", "cocktail", "plate", "background", "kind", "resp_r2", "delta_r"]]
strata = {"all": lambda x: x, "NGN2": lambda x: x[x.background == "NGN2"], "ASCL1": lambda x: x[x.background == "ASCL1"],
          "multi": lambda x: x[x.kind == "multi"]}
rows = []
cases = list(d.case.unique()) + ["pooled"]
for case in cases:
    mc = M if case == "pooled" else M[M.case == case]
    for sn, sf in strata.items():
        ms = sf(mc)
        for m, g in ms.groupby("method"):
            rows.append(dict(case=case, stratum=sn, method=m, n=len(g), resp_r2=g.resp_r2.median(), delta_r=g.delta_r.median()))
med = pd.DataFrame(rows)
med.to_csv(f"{MD}/results/medians.csv", index=False)
OTHERS = ["STATE s42", "additive x k", "additive", "additive (nearest dose)", "nearest-dose copy", "Linear", "train-mean",
          "copy control", "additive (ORACLE single)"]
DEVO = [m for m in M.method.unique() if m.startswith("Devo")]
prow = []
for case in cases:
    mc = M if case == "pooled" else M[M.case == case]
    for sn, sf in strata.items():
        ms = sf(mc)
        W = {m: g.set_index("well") for m, g in ms.groupby("method")}
        for dv in DEVO:
            same_seed = [x for x in DEVO if x != dv and x.split()[-1] == dv.split()[-1] and x.split()[2] == dv.split()[2]]
            for o in OTHERS + same_seed:
                if dv not in W or o not in W:
                    continue
                for met in ("resp_r2", "delta_r"):
                    j = W[dv][[met]].join(W[o][[met]], rsuffix="_o", how="inner").dropna()
                    if len(j) < 3:
                        continue
                    diff = j[met] - j[f"{met}_o"]
                    try:
                        p = wilcoxon(diff).pvalue if (diff != 0).any() else 1.0
                    except ValueError:
                        p = np.nan
                    prow.append(dict(case=case, stratum=sn, devo=dv, other=o, metric=met, n=len(j),
                                     median_diff=diff.median(), pct_devo_higher=100 * (diff > 0).mean(), wilcoxon_p=p))
pair = pd.DataFrame(prow)
pair.to_csv(f"{MD}/results/paired.csv", index=False)
pd.set_option("display.width", 250)
show = ["Devo gene cont seed-mean", "Devo lat cont seed-mean", "Devo gene table seed-mean", "Devo lat table seed-mean",
        "Devo gene soft seed-mean", "Devo lat soft seed-mean", "STATE s42", "additive x k", "additive",
        "additive (nearest dose)", "nearest-dose copy", "Linear", "train-mean", "copy control", "ceiling",
        "additive (ORACLE single)"]
for met in ("resp_r2", "delta_r"):
    t = med[med.stratum == "all"].pivot(index="method", columns="case", values=met).reindex(show)
    print(f"\nmedian {met}, all wells\n" + t.round(3).to_string())
print("\nn wells:", med[(med.stratum == "all") & (med.method == "additive")].set_index("case").n.to_dict())
for dv in ("Devo gene cont seed-mean", "Devo lat cont seed-mean"):
    for met in ("resp_r2", "delta_r"):
        t = pair[(pair.devo == dv) & (pair.metric == met) & pair.other.isin(["STATE s42", "additive x k", "additive", "nearest-dose copy", "Linear"])]
        t = t.assign(s=lambda x: x.median_diff.round(3).astype(str) + ", " + x.pct_devo_higher.round(0).astype(int).astype(str) + "%, p=" + x.wilcoxon_p.map(lambda v: f"{v:.1g}"))
        print(f"\n{dv} - other, {met} (median diff, % wells Devo higher, Wilcoxon p)\n" +
              t.pivot_table(index=["case", "stratum"], columns="other", values="s", aggfunc="first").to_string())
for v in ("cont", "table", "soft"):
    for met in ("resp_r2", "delta_r"):
        t = pair[pair.devo.str.startswith(f"Devo lat {v} ") & (pair.other == pair.devo.str.replace("Devo lat", "Devo gene")) & (pair.metric == met)]
        t = t.assign(seed=t.devo.str.split().str[-1], s=lambda x: x.median_diff.round(3).astype(str) + ", " +
                     x.pct_devo_higher.round(0).astype(int).astype(str) + "%, p=" + x.wilcoxon_p.map(lambda q: f"{q:.1g}"))
        print(f"\nlatent+OT - gene+random, variant {v}, {met} (same seed; median diff, % wells latent higher, Wilcoxon p)\n" +
              t.pivot_table(index=["case", "stratum"], columns="seed", values="s", aggfunc="first").to_string())
print("SUMMARY_DONE")
