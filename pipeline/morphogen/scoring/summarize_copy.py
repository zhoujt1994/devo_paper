"""Step 9 of methods/4a_02_morphogen_heldout_combinations.md.

Inputs:  <work>/morphogen/morph_dose/deployed_copy/results/scores_deployed_copy.csv (step 9 of methods/4a_02_morphogen_heldout_combinations.md).
Outputs: <work>/morphogen/morph_dose/deployed_copy/results/medians.csv and paired.csv (both stored under the same sub-path of source_data/morphogen/).

Medians and paired tests (Devo seed-mean - copy, STATE - copy) by class, on wells where the copy is defined.
"""
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1] / "lib"))
import mpaths as MP  # noqa: E402  (locations; also puts <repo>/code on sys.path)
import sys
sys.dont_write_bytecode = True
import numpy as np, pandas as pd
from scipy.stats import wilcoxon
D = MP.DEPCOPY
d = pd.read_csv(f"{D}/results/scores_deployed_copy.csv")
d["well"] = d.cocktail + "|" + d.plate
key = ["well", "cocktail", "plate", "background", "class"]
M = []
for mdl in ("Devo", "STATE"):
    g = d[d.arm.str.match(rf"{mdl} s\d+$")]
    assert g.groupby("well").arm.nunique().eq(3).all() and g.well.nunique() == 162
    M.append(g.groupby(key, as_index=False)[["resp_r2", "delta_r"]].mean().assign(method=f"{mdl} seed-mean"))
    M.append(g.assign(method=g.arm))
M.append(d[~d.arm.str.match(r"(Devo|STATE) s\d+$")].assign(method=lambda x: x.arm))
M = pd.concat(M, ignore_index=True)
covered = set(M[M.method == "nearest-dose copy"].well)
rows = []
for cl in ("known_set", "new_set", "all"):
    for sub in ("all wells", "copy-defined wells"):
        m = M if cl == "all" else M[M["class"] == cl]
        if sub != "all wells":
            m = m[m.well.isin(covered)]
        for meth, g in m.groupby("method"):
            rows.append(dict(cls=cl, subset=sub, method=meth, n=len(g), resp_r2=g.resp_r2.median(), delta_r=g.delta_r.median()))
med = pd.DataFrame(rows); med.to_csv(f"{D}/results/medians.csv", index=False)
prow = []
for cl in ("known_set", "new_set", "all"):
    m = M if cl == "all" else M[M["class"] == cl]
    W = {k: g.set_index("well") for k, g in m.groupby("method")}
    for a in ("Devo seed-mean", "STATE seed-mean", "Devo s42", "STATE s42", "Devo s7", "Devo s13"):
        for o in ("nearest-dose copy", "STATE seed-mean", "additive x k"):
            if a == o or o not in W:
                continue
            for met in ("resp_r2", "delta_r"):
                j = W[a][[met]].join(W[o][[met]], rsuffix="_o", how="inner").dropna()
                if len(j) < 3:
                    prow.append(dict(cls=cl, model=a, other=o, metric=met, n=len(j))); continue
                df = j[met] - j[f"{met}_o"]
                prow.append(dict(cls=cl, model=a, other=o, metric=met, n=len(j), median_diff=df.median(),
                                 pct_higher=100 * (df > 0).mean(), wilcoxon_p=wilcoxon(df).pvalue))
pr = pd.DataFrame(prow); pr.to_csv(f"{D}/results/paired.csv", index=False)
pd.set_option("display.width", 250)
show = ["Devo seed-mean", "Devo s42", "Devo s7", "Devo s13", "STATE seed-mean", "STATE s42", "nearest-dose copy",
        "additive x k", "additive", "Linear", "copy control", "ceiling"]
for met in ("resp_r2", "delta_r"):
    print(f"\nmedian {met}"); print(med.pivot_table(index="method", columns=["cls", "subset"], values=met).reindex(show).round(3).to_string())
print("\npaired (median diff, % wells model higher, Wilcoxon p)")
print(pr.round(4).to_string())
print("SUMMARY_DONE")
