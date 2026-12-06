#!/usr/bin/env python
"""Step 9 of methods/4a_02_morphogen_heldout_combinations.md: STATE (3 seeds) and the nearest-dose copy on the deployed split.

Inputs:  <work>/morphogen/deployed/results_state_morph1980_v3*/step000000/ (step 5 of methods/4a_02_morphogen_heldout_combinations.md), <work>/morphogen/deployed/results_hoct_morph1980_v3_scratch*/
         (step 4 of methods/4a_02_morphogen_heldout_combinations.md), <work>/morphogen/design/panelB_model_arms.csv (step 7 of methods/4a_02_morphogen_heldout_combinations.md), the training list and the class table.
Outputs: <work>/morphogen/morph_dose/deployed_copy/results/scores_deployed_copy.csv (stored under the same sub-path of
         source_data/morphogen/) and copy_coverage.csv.
In this file the arms `Devo s42`, `Devo s7`, `Devo s13` are the Devo runs of the first launcher (not drawn in the paper).

Nearest-dose copy on the DEPLOYED Figure 4B split (162 test wells: 122 known-set + 40 new-set). Scoring only.

Scorer: scoring/score_fold.py (build_nulls_for, score_arrays, load3), validated there to reproduce
design/panelB_model_arms.csv to 1e-6. Training set = the deployed one (morphogen/train_cocktails_from_train_zarr.txt, 55).
Models: Devo scratch (deployed/results_hoct_morph1980_v3_scratch{,_s7,_s13}/step010000 = the Figure 4B gene+random bars)
and STATE (deployed/results_state_morph1980_v3{,_s7,_s13}/step000000). Every model row is asserted equal to the
panelB_model_arms.csv row (atol 1e-6), so the half split used for the copy below is the Figure 4B split.

NEAREST-DOSE COPY for test well (c, p): candidates = TRAINING cocktails with exactly the same set of non-zero
factors as c, measured on the same plate p with >= 40 cells. Distance = sum over the factors of the set of
|log10 dose_c - log10 dose_c'|. Prediction = the measured response (mean over all the candidate's cells on p minus
the plate's control mean, the same `resp` the additive baseline uses) of the candidate at minimum distance; ties
(np.isclose) averaged. Undefined (NaN, well not scored for this arm) when no candidate exists -- by construction for
every new-set well, whose factor set is absent from training.
Pred is scored with the score_arrays body (same rng split, same top-50 genes, delta_r vs the exact-single additive).
"""
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1] / "lib"))
import mpaths as MP  # noqa: E402  (locations; also puts <repo>/code on sys.path)
import os, sys
sys.dont_write_bytecode = True
import numpy as np, pandas as pd
sys.path.insert(0, MP.SCORING)
import score_fold as S                         # noqa: E402
A, B, SC = S.A, S.B, S.SC
OUT = MP.DEPCOPY
R2, F4 = S.R2, S.F4
train = open(f"{S.CV}/../morphogen/train_cocktails_from_train_zarr.txt").read().split()
assert len(train) == 55
additive, train_mu, k_sat, linear, _ = S.build_nulls_for(train)
X, cocktail, plate = B.load_cells()
cks = sorted(set(cocktail))
doses = pd.DataFrame([A.parse(c) for c in cks], index=cks)[A.FACTORS]
rows_of = {}
for i, (c, p) in enumerate(zip(cocktail, plate)):
    rows_of.setdefault((c, p), []).append(i)
ctrl = {p: np.asarray(rows_of[(A.CONTROL, p)]) for p in B.KEEP}
fset = lambda c: tuple(f for f in A.FACTORS if doses.loc[c, f] > 0)


def copy_pred(c, p):
    s = fset(c)
    cand = [t for t in train if t != A.CONTROL and fset(t) == s and (t, p) in rows_of
            and len(rows_of[(t, p)]) >= SC.MIN_CELLS]
    if not cand:
        return None, "", np.nan
    dist = {t: sum(abs(np.log10(doses.loc[c, f]) - np.log10(doses.loc[t, f])) for f in s) for t in cand}
    m = min(dist.values())
    near = [t for t in cand if np.isclose(dist[t], m)]
    resp = [B.mean_rows(X, np.asarray(rows_of[(t, p)])) - B.mean_rows(X, ctrl[p]) for t in near]
    return np.mean(resp, axis=0), " | ".join(near), m


ship = pd.read_csv(f"{F4}/panelB_model_arms.csv")
runs = {"Devo s42": (f"{R2}/results_hoct_morph1980_v3_scratch/step010000", "scratch", 10000, "Devo (scratch)"),
        "Devo s7": (f"{R2}/results_hoct_morph1980_v3_scratch_s7/step010000", "scratch s7", 10000, None),
        "Devo s13": (f"{R2}/results_hoct_morph1980_v3_scratch_s13/step010000", "scratch s13", 10000, None),
        "STATE s42": (f"{R2}/results_state_morph1980_v3/step000000", "STATE", 0, "STATE"),
        "STATE s7": (f"{R2}/results_state_morph1980_v3_s7/step000000", "STATE s7", 0, "STATE s7"),
        "STATE s13": (f"{R2}/results_state_morph1980_v3_s13/step000000", "STATE s13", 0, "STATE s13")}
out, ref = [], None
for name, (path, marm, step, sarm) in runs.items():
    Xg, Xt, Xc, cond, pl = S.load3(path)
    if ref is None:
        ref = (Xt, Xc, cond, pl)
    else:
        assert np.array_equal(ref[2], cond) and np.array_equal(ref[3], pl) and np.allclose(ref[0], Xt) and np.allclose(ref[1], Xc), name
    df = S.score_arrays(Xg, Xt, Xc, cond, pl, name, additive, train_mu, k_sat, linear)
    s = ship[(ship.model_arm == marm) & (ship.step == step)]
    sarm = sarm or s.arm[~s.arm.isin(["Linear", "additive", "additive x k", "ceiling", "copy control", "train-mean"])].iloc[0]
    mm = df[df.arm == name].merge(s[s.arm == sarm], on=["cocktail", "plate"], suffixes=("", "_ship"))
    assert len(mm) == 162, (name, len(mm))
    for col in ("resp_r2", "delta_r"):
        assert np.allclose(mm[col], mm[f"{col}_ship"], atol=1e-6, equal_nan=True), (name, col)
    print(f"{name}: 162 rows equal panelB_model_arms.csv ({marm}, step {step}, arm '{sarm}')", flush=True)
    out.append(df if ref is not None and len(out) == 0 else df[df.arm == name])
d = pd.concat(out, ignore_index=True)
# nearest-dose copy, same loop / rng as score_arrays
Xt, Xc, cond, pl = ref
rng = np.random.default_rng(SC.SEED)
rows, cov = [], []
for (cc, pp), idx in pd.Series(range(len(cond))).groupby([cond, pl]):
    idx = np.asarray(idx)
    if len(idx) < SC.MIN_CELLS:
        continue
    add = additive(cc, pp)
    if add is None:
        continue
    iA, iB = np.array_split(rng.permutation(idx), 2)
    true_A = Xt[iA].mean(0) - Xc[iA].mean(0); true_B = Xt[iB].mean(0) - Xc[iB].mean(0)
    int_A, int_B = true_A - add, true_B - add
    sel = np.argsort(-np.abs(true_A))[:SC.TOP_N]; selI = np.argsort(-np.abs(int_A))[:SC.TOP_N]
    pred, src, dist = copy_pred(cc, pp)
    cov.append(dict(cocktail=cc, plate=pp, factor_set="+".join(fset(cc)), copy_from=src, log10_dist=dist))
    if pred is None:
        continue
    rows.append(dict(arm="nearest-dose copy", cocktail=cc, plate=pp, background=B.BG_OF[pp], n_cells=len(idx),
                     resp_r2=SC.r2(true_B[sel], pred[sel]), resp_r=SC.pear(pred[sel], true_B[sel]),
                     delta_r=SC.pear(pred[selI] - add[selI], int_B[selI]),
                     delta_r2=SC.r2(int_B[selI], pred[selI] - add[selI])))
d = pd.concat([d, pd.DataFrame(rows)], ignore_index=True)
cls = pd.read_csv(MP.CONFIGS + "/m2_cocktail_class.csv").set_index("cocktail")["class"]
d["class"] = d.cocktail.map(cls); assert d["class"].notna().all()
cov = pd.DataFrame(cov); cov["class"] = cov.cocktail.map(cls)
assert len(cov) == 162
d.to_csv(f"{OUT}/results/scores_deployed_copy.csv", index=False)
cov.to_csv(f"{OUT}/results/copy_coverage.csv", index=False)
print(f"copy defined for {cov.copy_from.ne('').sum()} of 162 wells; by class "
      f"{cov.assign(ok=cov.copy_from.ne('')).groupby('class').ok.agg(['sum','size']).to_dict('index')}; "
      f"ties averaged in {cov.copy_from.str.contains(' [|] ').sum()} wells")
print("DEPLOYED_COPY_DONE")
