#!/usr/bin/env python
"""Step 5 of methods/4a_04_morphogen_cross_validation.md: scores of one leave-factor-set-out fold and seed. Also the module that
steps 8 and 9 of methods/4a_02_morphogen_heldout_combinations.md import (build_nulls_for, score_arrays, load3, validate).

Inputs:  <work>/morphogen/morph_cv/devo/results_fold<k>[_s<seed>]/step010000/ (step 3 of methods/4a_04_morphogen_cross_validation.md), <work>/morphogen/morph_cv/state/fold<k>[_s<seed>]/pred/
         (step 4 of methods/4a_04_morphogen_cross_validation.md), <work>/morphogen/morph_cv/folds/*.csv (step 1 of methods/4a_04_morphogen_cross_validation.md), the processed matrix of step 6 of methods/4a_01_morphogen_panels_design_and_split.md.
Outputs: <work>/morphogen/morph_cv/results/scores_fold<k>[_s<seed>].csv.

Score one leave-factor-set-out fold with the Figure 4B scorer logic.

SCORER. score_arrays() is score_model_arms_v3.score_one (lib/score_model_arms_v3.py)
with the three matrices passed in -- the same body rescore_scale.py uses and asserted against
design/panelB_model_arms.csv. RAW convention: generated values are used as written (no floor, no rescale).
Metrics: resp_r2 (top-50 |true_A| genes, half B), delta_r (top-50 |int_A| genes), per well =
(cocktail, plate) with >= 40 cells and a defined additive prediction.

NULLS. build_nulls_for(train) is score_model_arms_v3.build_nulls + build_linear
(lib/score_model_arms_v3.py, build_nulls and build_linear) with ONE change: the training set is passed in instead of
A.train_v3(cks, doses). additive (singles, identical in every fold), additive x k (k fitted on the
fold's TRAINING multi-factor cocktails), train-mean (mean response over the fold's training
cocktails per plate), Linear (per-plate OLS on the fold's training cocktails, intercept dropped)
and copy control are therefore recomputed per fold. Cells come from B.load_cells (the processed
1980-panel h5ad on the kept plates), as in the original.

VALIDATE=1: build the nulls with the DEPLOYED training set and score the original Devo scratch
step-10000 adatas; every row must equal design/panelB_model_arms.csv (atol 1e-6), which checks the
copied build_nulls and score_one against the original.

Env: FOLD=<k>, SEED (default 42) (or VALIDATE=1). Writes results/scores_fold<k>[_s<seed>].csv.
"""
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1] / "lib"))
import mpaths as MP  # noqa: E402  (locations; also puts <repo>/code on sys.path)
import os
import sys

sys.dont_write_bytecode = True
import anndata as ad
import numpy as np
import pandas as pd

F4 = MP.F4
R2 = MP.R2
CV = MP.CV
sys.path.insert(0, MP.LIB)
import panel_a_design_matrix as A        # noqa: E402
import panel_b_unseen_combo_v3 as B      # noqa: E402
import score_model_arms_v3 as SC         # noqa: E402  (constants r2/pear/dense/TOP_N/MIN_CELLS/SEED)


def build_nulls_for(train_set):
    """SC.build_nulls with `train` given. Body otherwise copied."""
    X, cocktail, plate = B.load_cells()
    cks = sorted(set(cocktail))
    doses = pd.DataFrame([A.parse(c) for c in cks], index=cks)
    nz = (doses[A.FACTORS] > 0).sum(1)
    singles = sorted(doses.index[nz == 1])          # == train_v3's `singles`
    train = set(train_set)
    assert A.CONTROL in train and set(singles) <= train and train <= set(cks)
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
            if (c, p) not in rows_of or len(rows_of[(c, p)]) < SC.MIN_CELLS:
                continue
            t_, a_ = resp(c, p), additive(c, p)
            if a_ is None:
                continue
            sel = np.argsort(-np.abs(t_))[:SC.TOP_N]
            num += float(a_[sel] @ t_[sel])
            den += float(a_[sel] @ a_[sel])
            n_fit += 1
    k_sat = num / den
    print(f"nulls built: global saturation k = {k_sat:.4f} from {n_fit} training points", flush=True)
    linear = SC.build_linear(X, rows_of, ctrl, doses, train, cks)   # takes `train` as argument
    return additive, train_mu, k_sat, linear, dict(k_sat=k_sat, n_kfit=n_fit)


def score_arrays(Xg, Xt, Xc, cond, plate, label, additive, train_mu, k_sat, linear):
    """score_model_arms_v3.score_one, body unchanged after the adata reads (model label passed in)."""
    r2, pear = SC.r2, SC.pear
    rng = np.random.default_rng(SC.SEED)
    rows = []
    for (cc, pp), idx in pd.Series(range(len(cond))).groupby([cond, plate]):
        idx = np.asarray(idx)
        if len(idx) < SC.MIN_CELLS:
            continue
        add = additive(cc, pp)
        if add is None:
            continue
        iA, iB = np.array_split(rng.permutation(idx), 2)
        true_A = Xt[iA].mean(0) - Xc[iA].mean(0)
        true_B = Xt[iB].mean(0) - Xc[iB].mean(0)
        gen_B = Xg[iB].mean(0) - Xc[iB].mean(0)
        int_A, int_B = true_A - add, true_B - add
        sel = np.argsort(-np.abs(true_A))[:SC.TOP_N]
        selI = np.argsort(-np.abs(int_A))[:SC.TOP_N]
        arms = {label: gen_B, "additive x k": k_sat * add, "additive": add,
                "Linear": linear("Linear", cc, pp),
                "train-mean": train_mu[pp], "copy control": np.zeros_like(add),
                "ceiling": true_A}
        arms = {k: v for k, v in arms.items() if v is not None}
        for name, pred in arms.items():
            rows.append(dict(arm=name, cocktail=cc, plate=pp,
                             background=B.BG_OF[pp], n_cells=len(idx),
                             resp_r2=r2(true_B[sel], pred[sel]),
                             resp_r=pear(pred[sel], true_B[sel]),
                             delta_r=pear(pred[selI] - add[selI], int_B[selI]),
                             delta_r2=r2(int_B[selI], pred[selI] - add[selI])))
    return pd.DataFrame(rows)


def load3(path):
    g, t, c = (ad.read_h5ad(f"{path}/morphogen_test_{n}_adata.h5ad")
               for n in ("generated", "true", "ctrl"))
    Xg, Xt, Xc = SC.dense(g), SC.dense(t), SC.dense(c)
    assert Xg.shape == Xt.shape == Xc.shape, path
    cond = t.obs["condition"].astype(str).to_numpy()
    plate = t.obs["real_cell_type"].astype(str).to_numpy()
    assert (plate == c.obs["real_cell_type"].astype(str).to_numpy()).all(), path
    assert np.isfinite(Xg).all(), f"{path}: non-finite generated values"
    return Xg, Xt, Xc, cond, plate


def validate():
    train = open(f"{CV}/../morphogen/train_cocktails_from_train_zarr.txt").read().split()
    assert len(train) == 55
    additive, train_mu, k_sat, linear, _ = build_nulls_for(train)
    Xg, Xt, Xc, cond, plate = load3(f"{R2}/results_hoct_morph1980_v3_scratch/step010000")
    df = score_arrays(Xg, Xt, Xc, cond, plate, "Devo (scratch)", additive, train_mu, k_sat, linear)
    ship = pd.read_csv(f"{F4}/panelB_model_arms.csv")
    s = ship[(ship.model_arm == "scratch") & (ship.step == 10000)]
    m = df.merge(s, on=["arm", "cocktail", "plate"], suffixes=("", "_ship"))
    assert len(m) == len(df) == len(s), (len(m), len(df), len(s))
    for col in ("resp_r2", "resp_r", "delta_r", "delta_r2"):
        assert np.allclose(m[col], m[f"{col}_ship"], atol=1e-6, equal_nan=True), col
    print(f"VALIDATE OK: {len(df)} rows ({df.arm.nunique()} arms x "
          f"{len(df) // df.arm.nunique()} wells) equal design/panelB_model_arms.csv scratch step 10000")


def main():
    if os.environ.get("VALIDATE") == "1":
        return validate()
    k = int(os.environ["FOLD"])
    fa = pd.read_csv(f"{CV}/folds/fold_assignment.csv")
    train = fa.cocktail[fa.fold != k].tolist()
    test = set(fa.cocktail[fa.fold == k])
    additive, train_mu, k_sat, linear, info = build_nulls_for(train)
    seed = int(os.environ.get("SEED", "42"))
    suf = "" if seed == 42 else f"_s{seed}"          # same suffix rule as the launchers
    paths = {"Devo (scratch)": f"{CV}/devo/results_fold{k}{suf}/step010000",
             "STATE": f"{CV}/state/fold{k}{suf}/pred"}
    out, ref = [], None
    for label, path in paths.items():
        Xg, Xt, Xc, cond, plate = load3(path)
        assert set(cond) == test, f"{label}: test adata cocktails != fold {k} test set"
        if ref is None:
            ref = (Xt, Xc, cond, plate)
        else:   # same cells, same order -> same half split, same nulls
            assert np.array_equal(ref[2], cond) and np.array_equal(ref[3], plate)
            assert np.allclose(ref[0], Xt) and np.allclose(ref[1], Xc), \
                f"{label}: true/ctrl matrices differ from the Devo adatas"
        df = score_arrays(Xg, Xt, Xc, cond, plate, label, additive, train_mu, k_sat, linear)
        df["source"] = label
        out.append(df)
    d0, d1 = out
    nulls0 = d0[d0.arm != "Devo (scratch)"].drop(columns="source").reset_index(drop=True)
    nulls1 = d1[d1.arm != "STATE"].drop(columns="source").reset_index(drop=True)
    pd.testing.assert_frame_equal(nulls0, nulls1)          # nulls identical in both passes
    d = pd.concat([d0, d1[d1.arm == "STATE"]], ignore_index=True).drop(columns="source")
    d.insert(0, "fold", k)
    d.insert(1, "seed", seed)
    d["k_sat"] = info["k_sat"]
    exp = pd.read_csv(f"{CV}/folds/multi_wells.csv")
    exp = exp[(exp.fold == k) & exp.scorable]
    got = set(map(tuple, d[["cocktail", "plate"]].drop_duplicates().values))
    want = set(map(tuple, exp[["cocktail", "plate"]].values))
    assert got == want, f"fold {k}: scored wells {len(got)} != expected {len(want)}"
    for a in ("Devo (scratch)", "STATE", "additive", "Linear", "train-mean", "copy control"):
        assert (d.arm == a).sum() == len(want), a
    os.makedirs(f"{CV}/results", exist_ok=True)
    d.to_csv(f"{CV}/results/scores_fold{k}{suf}.csv", index=False)
    print(f"fold {k} seed {seed}: {len(want)} wells scored; k = {info['k_sat']:.4f}")
    print(d.groupby("arm")[["resp_r2", "delta_r"]].median().round(3).to_string())


if __name__ == "__main__":
    main()
