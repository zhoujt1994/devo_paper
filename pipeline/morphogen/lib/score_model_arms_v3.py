#!/usr/bin/env python
"""Step 7 of methods/4a_02_morphogen_heldout_combinations.md: score the runs of the first launchers on the deployed split. Also imported
as a module (`SC`: r2, pear, dense, build_nulls, build_linear, TOP_N, MIN_CELLS, SEED) by every other scorer.

Inputs:  <work>/morphogen/deployed/results_*/step*/morphogen_test_{generated,true,ctrl}_adata.h5ad (steps 4, 5 and 6 of methods/4a_02_morphogen_heldout_combinations.md),
         <work>/morphogen/datasets/morphogen_adata_panel1980_processed.h5ad (step 6 of methods/4a_01_morphogen_panels_design_and_split.md), the metadata table.
Outputs: <work>/morphogen/design/panelB_model_arms.csv (reference rows for the checks of steps 8 and 9 of methods/4a_02_morphogen_heldout_combinations.md,
         step 5 of methods/4a_03_morphogen_background_transfer.md, step 5 of methods/4a_04_morphogen_cross_validation.md, and for step 1 of methods/4a_05_morphogen_marker_programs.md).
An arm whose folder is absent is skipped. The paper uses the arms scratch, STATE and CellFlow (seeds 42, 7, 13).
The text below is the description of the metrics by the author of the script.

Score every trained morphogen1980_v3 checkpoint on panel b's metrics.

One code path for every arm. The model arms and the four model-free nulls are measured on
the SAME cells, with the SAME gene selection and the SAME half-split, so a difference
between them is a difference in the prediction and nothing else.

WHAT IS READ. `results_hoct_morph1980_v3[_arm]/step*/` holds the three adatas that
eval_fm_morphogen.py writes: generated, true and ctrl, row-aligned, each carrying
`condition` (the cocktail) and `real_cell_type` (the PLATE, because the v3 zarr puts the
plate there). Every control row is on the same plate as its target, which this script
asserts rather than assumes.

THE NULLS come from the full processed h5ad, not from the test adatas, because they are
built out of TRAINING cocktails that are not in the test set:

  additive        the sum of the single-factor responses, same plate, all from training
  additive x k    the same sum shrunk by one global k fitted on the TRAINING multi-factor
                  cocktails. Combinations in this screen are sub-additive, driven by FGF8, and k absorbs that so the rest of the panel
                  tests cocktail-specific interactions rather than a global discount.
  train-mean      the mean response over the training cocktails on that plate
  copy control    predict no response at all

TWO METRICS, because they fail differently and a model can fail either way:

  response R^2    direction AND magnitude of the response. Scale-sensitive.
  delta Pearson   the direction of what additivity misses. The target is the measured
                  response minus the additive prediction.

ON THE DELTA METRIC `copy control` IS THE FLOOR, NOT ZERO. Its interaction prediction is
minus the additive vector, and the true interaction is close to -0.18 times that vector, so
a model that learned nothing cocktail-specific still scores about 0.69. Any delta Pearson at
or below the copy-control line means nothing was learned there. The script prints the paired
Wilcoxon test against every null for exactly this reason: at step 45,000 the brain arm beat
`additive x k` by +0.005 with p = 0.50, which is a coin flip, not a win.

Writes panelB_model_arms.csv with one row per (arm, checkpoint, cocktail, plate).

Run: python score_model_arms_v3.py
"""
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1] / "lib"))
import mpaths as MP  # noqa: E402  (locations; also puts <repo>/code on sys.path)
import glob
import os
import re
import sys

import anndata as ad
import numpy as np
import pandas as pd
from scipy.stats import pearsonr, wilcoxon

HERE = MP.F4          # output folder of panelB_model_arms.csv
sys.path.insert(0, MP.LIB)
import panel_a_design_matrix as A                       # noqa: E402
import panel_b_unseen_combo_v3 as B                     # noqa: E402

REPO = MP.R2
TOP_N, MIN_CELLS, SEED = 50, 40, 0
# Every arm writes the same three files and is scored through one path. The paper uses three arms on the deployed
# split: `scratch` (Devo from random initialization, the runs of the first launcher), STATE and CellFlow. Seed 42 has no suffix;
# the label of another seed is `<arm> s<seed>`, as in the launchers.
ARM_DIR = {"scratch": "results_hoct_morph1980_v3_scratch",
           "CellFlow": "results_cellflow_morph1980_v3",
           "STATE": "results_state_morph1980_v3"}
for _base in ("scratch", "STATE", "CellFlow"):
    for _sd in (7, 13):
        ARM_DIR[f"{_base} s{_sd}"] = f"{ARM_DIR[_base]}_s{_sd}"


def r2(true, pred):
    ss = float(np.sum((true - true.mean()) ** 2))
    return np.nan if ss == 0 else 1.0 - float(np.sum((true - pred) ** 2)) / ss


def pear(a, b):
    return np.nan if np.std(a) == 0 or np.std(b) == 0 else pearsonr(a, b)[0]


def dense(a):
    return np.asarray(a.X.todense() if hasattr(a.X, "todense") else a.X)


def build_nulls():
    """Single-factor responses, the plate train-mean, and the global saturation k."""
    X, cocktail, plate = B.load_cells()
    cks = sorted(set(cocktail))
    doses = pd.DataFrame([A.parse(c) for c in cks], index=cks)
    train, singles, _ = A.train_v3(cks, doses)
    train = set(train)
    rows_of = {}
    for i, (c, p) in enumerate(zip(cocktail, plate)):
        rows_of.setdefault((c, p), []).append(i)
    rows_of = {k: np.asarray(v) for k, v in rows_of.items()}
    ctrl = {p: rows_of[(A.CONTROL, p)] for p in B.KEEP}

    def act(c):
        return {f: float(doses.loc[c, f]) for f in A.FACTORS if doses.loc[c, f] > 0}

    def resp(c, p):
        return B.mean_rows(X, rows_of[(c, p)]) - B.mean_rows(X, ctrl[p])

    single = {}
    for c in singles:
        a = act(c)
        f = next(iter(a))
        for p in B.KEEP:
            if (c, p) in rows_of:
                single[(p, f"{f}_{a[f]:g}")] = resp(c, p)
    train_mu = {p: np.mean([resp(c, p) for c in train
                            if c != A.CONTROL and (c, p) in rows_of], axis=0)
                for p in B.KEEP}

    def additive(c, p):
        a = act(c)
        ks = [f"{f}_{a[f]:g}" for f in a]
        return (None if not all((p, k) in single for k in ks)
                else np.sum([single[(p, k)] for k in ks], axis=0))

    num = den = 0.0
    n_fit = 0
    for c in train:
        if c == A.CONTROL or len(act(c)) < 2:
            continue
        for p in B.KEEP:
            if (c, p) not in rows_of or len(rows_of[(c, p)]) < MIN_CELLS:
                continue
            t_, a_ = resp(c, p), additive(c, p)
            if a_ is None:
                continue
            sel = np.argsort(-np.abs(t_))[:TOP_N]
            num += float(a_[sel] @ t_[sel])
            den += float(a_[sel] @ a_[sel])
            n_fit += 1
    k_sat = num / den
    print(f"nulls built: global saturation k = {k_sat:.4f} from {n_fit} training points")
    linear = build_linear(X, rows_of, ctrl, doses, train, cks)
    return additive, train_mu, k_sat, linear


def build_linear(X, rows_of, ctrl, doses, train, cks):
    """The `Linear` arm, defined exactly as Figures 2 and 3 define theirs.

    THE DEFINITION IS COPIED, NOT INVENTED. Figure 2 and Figure 3 use `dtlin`, documented in
    plot_bench_withbase.py line 5 as "per-gene expression change per day, fitted on the 7
    TRAINING studies, applied with the held-out study's own delta-days", and implemented in
    organoid_baselines_designA.py as

        pop = np.polyfit(np.array(days_x), np.vstack(pop_y), 1)[0]   # slope per day, [G]

    so it is an ordinary least squares fit of pseudobulk on the ABSOLUTE regressor, the
    slope is kept and the intercept is dropped, the fit is pooled over the training studies,
    it is done per CELL TYPE with a population fit as fallback, and the prediction is
    `source + slope x delta regressor`.

    THE MORPHOGEN TRANSLATION, term by term.

        day, one regressor          ->  the six morphogen DOSES, six regressors
        pseudobulk per study, day   ->  pseudobulk per cocktail, plate
        fitted on 7 training studies->  fitted on that plate's TRAINING cocktails
        per cell type               ->  per PLATE, which is what keys the source population
                                        here, and the plate is never short of data so the
                                        population fallback never fires
        source + slope x delta t    ->  control + slope . dose, because the source of every
                                        pair is the control and its dose vector is zero, so
                                        the predicted RESPONSE is slope . dose

    WHAT IS DELIBERATELY NOT DONE, because Figures 2 and 3 do not do it: no log transform of
    the regressor, no interaction terms, no ridge penalty and no feature standardisation.
    The raw dose is the regressor for
    the same reason the raw day is: it is the quantity the experiment actually set.

    The intercept is fitted and then dropped, exactly as `np.polyfit(...)[0]` drops it. The
    effect is that the arm predicts no response at zero dose by construction.

    `dtlinthr15`, the interval-matched variant that Figures 2 and 3 draw as their main-text
    `Linear`, has no morphogen translation: it keeps training pairs whose two endpoints are
    within 15 days of the target's, which is a neighbourhood on a ONE dimensional axis. The
    dose axis here is six dimensional and the screen holds 54 training cocktails, so a
    neighbourhood of comparable tightness would leave almost nothing to fit. This arm is
    therefore the translation of `dtlin`, the global fit, which Figures 2 and 3 draw as
    `Linear all`.
    """
    fits = {}
    for p_ in B.KEEP:
        tr = [c for c in sorted(train)
              if (c, p_) in rows_of and len(rows_of[(c, p_)]) >= MIN_CELLS]
        D = np.asarray([[float(doses.loc[c, f]) for f in A.FACTORS] for c in tr],
                       dtype=float)
        Y = np.asarray([B.mean_rows(X, rows_of[(c, p_)]) - B.mean_rows(X, ctrl[p_])
                        for c in tr], dtype=float)
        # ordinary least squares with an intercept column, then the intercept is dropped,
        # which is what np.polyfit(..., 1)[0] does in the Figure 2 and 3 code
        Daug = np.hstack([D, np.ones((len(D), 1))])
        coef, *_ = np.linalg.lstsq(Daug, Y, rcond=None)
        fits[p_] = coef[:len(A.FACTORS)]            # [6, G] slopes, one row per morphogen
        print(f"  Linear plate {p_}: OLS on {len(tr):3d} training cocktails, "
              f"{D.shape[1]} raw dose regressors, slopes {fits[p_].shape}")

    def predict(name, c, p_):
        if p_ not in fits or c not in doses.index:
            return None
        d = np.asarray([float(doses.loc[c, f]) for f in A.FACTORS], dtype=float)
        return d @ fits[p_]
    return predict


def score_one(path, arm, step, additive, train_mu, k_sat, linear):
    g, t, c = (ad.read_h5ad(f"{path}/morphogen_test_{n}_adata.h5ad")
               for n in ("generated", "true", "ctrl"))
    Xg, Xt, Xc = dense(g), dense(t), dense(c)
    assert Xg.shape == Xt.shape == Xc.shape, f"{path}: the three adatas are not aligned"
    cond = t.obs["condition"].astype(str).to_numpy()
    plate = t.obs["real_cell_type"].astype(str).to_numpy()
    cplate = c.obs["real_cell_type"].astype(str).to_numpy()
    assert (plate == cplate).all(), \
        f"{path}: {100 * (plate != cplate).mean():.1f}% of controls are on another plate"

    rng = np.random.default_rng(SEED)
    rows = []
    for (cc, pp), idx in pd.Series(range(len(cond))).groupby([cond, plate]):
        idx = np.asarray(idx)
        if len(idx) < MIN_CELLS:
            continue
        add = additive(cc, pp)
        if add is None:
            continue
        iA, iB = np.array_split(rng.permutation(idx), 2)
        true_A = Xt[iA].mean(0) - Xc[iA].mean(0)
        true_B = Xt[iB].mean(0) - Xc[iB].mean(0)
        gen_B = Xg[iB].mean(0) - Xc[iB].mean(0)
        int_A, int_B = true_A - add, true_B - add
        sel = np.argsort(-np.abs(true_A))[:TOP_N]
        selI = np.argsort(-np.abs(int_A))[:TOP_N]
        base = arm.split(" s")[0].split(" f")[0]
        label = arm if base in ("CellFlow", "STATE") else f"Devo ({arm})"
        arms = {label: gen_B, "additive x k": k_sat * add, "additive": add,
                "Linear": linear("Linear", cc, pp),
                "train-mean": train_mu[pp], "copy control": np.zeros_like(add),
                "ceiling": true_A}
        arms = {k: v for k, v in arms.items() if v is not None}
        for name, pred in arms.items():
            rows.append(dict(arm=name, step=step, model_arm=arm, cocktail=cc, plate=pp,
                             background=B.BG_OF[pp], n_cells=len(idx),
                             resp_r2=r2(true_B[sel], pred[sel]),
                             resp_r=pear(pred[sel], true_B[sel]),
                             delta_r=pear(pred[selI] - add[selI], int_B[selI]),
                             delta_r2=r2(int_B[selI], pred[selI] - add[selI])))
    return pd.DataFrame(rows)


def main():
    additive, train_mu, k_sat, linear = build_nulls()
    out = []
    for arm, d in ARM_DIR.items():
        for p in sorted(glob.glob(f"{REPO}/{d}/step*")):
            if not os.path.exists(f"{p}/morphogen_test_generated_adata.h5ad"):
                continue
            step = int(re.search(r"step(\d+)", os.path.basename(p)).group(1))
            df = score_one(p, arm, step, additive, train_mu, k_sat, linear)
            n = df.cocktail.nunique()
            print(f"scored {arm} step {step}: {len(df) // df.arm.nunique()} points, "
                  f"{n} cocktails")
            out.append(df)
    if not out:
        print("no eval output found yet")
        return
    d = pd.concat(out, ignore_index=True)
    d.to_csv(f"{HERE}/panelB_model_arms.csv", index=False)

    for (arm, step), k in d.groupby(["model_arm", "step"]):
        print(f"\n=== {arm}, checkpoint step {step} "
              f"({len(k) // k.arm.nunique()} points) ===")
        med = (k.groupby("arm")[["resp_r2", "resp_r", "delta_r"]].median()
               .reindex([x for x in ["ceiling", arm, f"Devo ({arm})", "additive x k",
                                     "additive",
                                     "Linear", "train-mean", "copy control"]
                         if x in set(k.arm)]))
        print(med.round(3).to_string())
        w = k.pivot_table(index=["cocktail", "plate"], columns="arm",
                          values=["resp_r2", "delta_r"])
        for metric in ("resp_r2", "delta_r"):
            print(f"  paired {metric}, Devo against each null:")
            for null in ("additive x k", "additive", "Linear",
                         "train-mean", "copy control"):
                try:
                    lab = (arm if arm.split(" s")[0].split(" f")[0] in ("CellFlow", "STATE")
                           else f"Devo ({arm})")
                    pr = w[metric][[lab, null]].dropna()
                except KeyError:
                    continue
                if len(pr) < 5:
                    continue
                diff = pr[lab] - pr[null]
                pv = wilcoxon(pr[lab], pr[null]).pvalue
                verdict = "WINS " if diff.median() > 0 else "LOSES"
                print(f"    {verdict} vs {null:<13s} {diff.median():+.4f}  "
                      f"{100 * (diff > 0).mean():5.1f}% of {len(pr)}  p={pv:.2e}")
    print(f"\nwrote {HERE}/panelB_model_arms.csv")


if __name__ == "__main__":
    main()
