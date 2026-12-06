#!/usr/bin/env python
"""Step 5 of methods/4a_03_morphogen_background_transfer.md: scores of one hold-out of the induction-background transfer.

Inputs:  <work>/morphogen/morph_bg/devo/results_<DIR>_fold<k>[_s<seed>]/step010000/ (step 3 of methods/4a_03_morphogen_background_transfer.md), <work>/morphogen/morph_bg/state/<DIR>_fold<k>/pred/
         (step 4 of methods/4a_03_morphogen_background_transfer.md, seed 42), <work>/morphogen/morph_bg/folds/bg_fold_assignment.csv (step 1 of methods/4a_03_morphogen_background_transfer.md), the processed matrix of step 6 of methods/4a_01_morphogen_panels_design_and_split.md.
Outputs: <work>/morphogen/morph_bg/results/scores_<DIR>_fold<k>[_s<seed>].csv.

Score one induction-background hold-out fold with the Figure 4B scorer logic.

score_arrays() = scoring/score_fold.py score_arrays (= score_model_arms_v3.score_one body,
validated there against design/panelB_model_arms.csv), plus ONE extra arm:

  background-blind   the same cocktail's measured response in the OTHER background:
                     mean over the source-background plates q holding the cocktail with >= 40 cells
                     of [mean(cocktail, q) - mean(control, q)], used as the predicted response on the
                     target plate (so it is applied to the target background's own control).

NULLS are rebuilt from the WELL-LEVEL training set of the fold, because a held-out cocktail is in
training on one background and not the other:
  additive        sum of same-plate single-factor responses (singles are always in training)
  additive x k    k fitted on the training multi-factor (cocktail, plate) points with >= 40 cells
  train-mean      mean response over the training cocktails on that plate
  Linear          per-plate OLS on the training cocktails of that plate (intercept dropped),
                  exactly build_linear with the per-plate training list
  copy control    zero
VALIDATE=1: with train wells = deployed training cocktails on every plate, the nulls and the scratch
step-10000 rows must equal design/panelB_model_arms.csv (checks the well-level rewrite of build_nulls).

Env: DIR, FOLD, SEED (default 42), or VALIDATE=1. Writes results/scores_<DIR>_fold<k>[_s<seed>].csv.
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
BG = MP.BG
sys.path.insert(0, MP.LIB)
import panel_a_design_matrix as A        # noqa: E402
import panel_b_unseen_combo_v3 as B      # noqa: E402
import score_model_arms_v3 as SC         # noqa: E402

PLATES_OF = {"NGN2": ["p1", "p3"], "ASCL1": ["p4", "p5"]}


def build_nulls_wells(train_wells):
    """train_wells: set of (cocktail, plate) in training."""
    X, cocktail, plate = B.load_cells()
    cks = sorted(set(cocktail))
    doses = pd.DataFrame([A.parse(c) for c in cks], index=cks)
    nz = (doses[A.FACTORS] > 0).sum(1)
    singles = sorted(doses.index[nz == 1])
    rows_of = {}
    for i, (c, p) in enumerate(zip(cocktail, plate)):
        rows_of.setdefault((c, p), []).append(i)
    rows_of = {k: np.asarray(v) for k, v in rows_of.items()}
    for c in singles + [A.CONTROL]:
        for p in B.KEEP:
            if (c, p) in rows_of:
                assert (c, p) in train_wells, f"single/control {(c, p)} not in training"
    ctrl = {p: rows_of[(A.CONTROL, p)] for p in B.KEEP}
    cache = {}

    def act(c):
        return {f: float(doses.loc[c, f]) for f in A.FACTORS if doses.loc[c, f] > 0}

    def resp(c, p):
        if (c, p) not in cache:
            cache[(c, p)] = B.mean_rows(X, rows_of[(c, p)]) - B.mean_rows(X, ctrl[p])
        return cache[(c, p)]

    single = {}
    for c in singles:
        a = act(c)
        f = next(iter(a))
        for p in B.KEEP:
            if (c, p) in rows_of:
                single[(p, f"{f}_{a[f]:g}")] = resp(c, p)
    train_mu = {p: np.mean([resp(c, q) for (c, q) in sorted(train_wells)
                            if q == p and c != A.CONTROL and (c, q) in rows_of], axis=0)
                for p in B.KEEP}

    def additive(c, p):
        a = act(c)
        ks = [f"{f}_{a[f]:g}" for f in a]
        return (None if not all((p, k) in single for k in ks)
                else np.sum([single[(p, k)] for k in ks], axis=0))

    num = den = 0.0
    n_fit = 0
    for (c, p) in sorted(train_wells):
        if c == A.CONTROL or len(act(c)) < 2:
            continue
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
    print(f"nulls: k = {k_sat:.4f} from {n_fit} training points", flush=True)

    fits = {}
    for p_ in B.KEEP:          # build_linear body with a per-plate training list
        tr = [c for (c, q) in sorted(train_wells)
              if q == p_ and (c, q) in rows_of and len(rows_of[(c, q)]) >= SC.MIN_CELLS]
        D = np.asarray([[float(doses.loc[c, f]) for f in A.FACTORS] for c in tr], dtype=float)
        Y = np.asarray([resp(c, p_) for c in tr], dtype=float)
        Daug = np.hstack([D, np.ones((len(D), 1))])
        coef, *_ = np.linalg.lstsq(Daug, Y, rcond=None)
        fits[p_] = coef[:len(A.FACTORS)]
        print(f"  Linear plate {p_}: OLS on {len(tr):3d} training cocktails", flush=True)

    def linear(name, c, p_):
        d = np.asarray([float(doses.loc[c, f]) for f in A.FACTORS], dtype=float)
        return d @ fits[p_]

    def bg_blind(c, p):
        tgt = B.BG_OF[p]
        src = [q for q in PLATES_OF["ASCL1" if tgt == "NGN2" else "NGN2"] if (c, q) in rows_of]
        good = [q for q in src if len(rows_of[(c, q)]) >= SC.MIN_CELLS]
        use = good or src
        if not use:
            return None
        for q in use:
            assert (c, q) in train_wells, f"background-blind source {(c, q)} is not a training well"
        return np.mean([resp(c, q) for q in use], axis=0)

    return additive, train_mu, k_sat, linear, bg_blind


def score_arrays(Xg, Xt, Xc, cond, plate, label, additive, train_mu, k_sat, linear, bg_blind):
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
        if bg_blind is not None:
            arms["background-blind"] = bg_blind(cc, pp)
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
    assert np.isfinite(Xg).all(), path
    return Xg, Xt, Xc, cond, plate


def all_wells():
    X, cocktail, plate = B.load_cells()
    return set(zip(cocktail, plate))


def validate():
    dep = set(open(f"{BG}/../morphogen/train_cocktails_from_train_zarr.txt").read().split())
    tw = {(c, p) for (c, p) in all_wells() if c in dep}
    nul = build_nulls_wells(tw)
    Xg, Xt, Xc, cond, plate = load3(f"{R2}/results_hoct_morph1980_v3_scratch/step010000")
    df = score_arrays(Xg, Xt, Xc, cond, plate, "Devo (scratch)", *nul[:4], None)
    ship = pd.read_csv(f"{F4}/panelB_model_arms.csv")
    s = ship[(ship.model_arm == "scratch") & (ship.step == 10000)]
    m = df.merge(s, on=["arm", "cocktail", "plate"], suffixes=("", "_ship"))
    assert len(m) == len(df) == len(s), (len(m), len(df), len(s))
    for col in ("resp_r2", "resp_r", "delta_r", "delta_r2"):
        assert np.allclose(m[col], m[f"{col}_ship"], atol=1e-6, equal_nan=True), col
    print(f"VALIDATE OK: {len(df)} rows equal design/panelB_model_arms.csv scratch step 10000")


def main():
    if os.environ.get("VALIDATE") == "1":
        return validate()
    d, k = os.environ["DIR"], int(os.environ["FOLD"])
    seed = int(os.environ.get("SEED", "42"))
    suf = "" if seed == 42 else f"_s{seed}"
    tgt = PLATES_OF[d.split("_to_")[1]]
    fa = pd.read_csv(f"{BG}/folds/bg_fold_assignment.csv")
    held = set(fa.cocktail[fa.group == k])
    heldw = {(c, p) for (c, p) in all_wells() if c in held and p in tgt}
    tw = all_wells() - heldw
    nul = build_nulls_wells(tw)
    tag = f"{d}_fold{k}"
    paths = {"Devo (scratch)": f"{BG}/devo/results_{tag}{suf}/step010000"}
    st = f"{BG}/state/{tag}{suf}/pred"
    state_seed = seed
    if not os.path.exists(f"{st}/morphogen_test_ctrl_adata.h5ad") and seed != 42:
        # STATE was trained at seed 42 only: Devo seed s is paired with STATE seed 42 (same cells)
        st, state_seed = f"{BG}/state/{tag}/pred", 42
    devo_only = os.environ.get("DEVO_ONLY") == "1"   # interim look before STATE finishes
    if not devo_only and os.path.exists(f"{st}/morphogen_test_ctrl_adata.h5ad"):
        paths["STATE"] = st
    else:
        print(f"NOTE: no STATE predictions at {st}; scoring Devo only", flush=True)
    out, ref = [], None
    for label, path in paths.items():
        Xg, Xt, Xc, cond, plate = load3(path)
        assert set(zip(cond, plate)) == heldw, f"{label}: test wells != held-out wells"
        if ref is None:
            ref = (Xt, Xc, cond, plate)
        else:
            assert np.array_equal(ref[2], cond) and np.array_equal(ref[3], plate)
            assert np.allclose(ref[0], Xt) and np.allclose(ref[1], Xc)
        df = score_arrays(Xg, Xt, Xc, cond, plate, label, *nul)
        out.append(df[df.arm == label] if out else df)
    dd = pd.concat(out, ignore_index=True)
    dd.insert(0, "direction", d)
    dd.insert(1, "fold", k)
    dd.insert(2, "seed", seed)
    dd["state_seed"] = state_seed
    exp = pd.read_csv(f"{BG}/../morph_cv/folds/multi_wells.csv")
    want = {(c, p) for c, p, s in zip(exp.cocktail, exp.plate, exp.scorable) if s and (c, p) in heldw}
    got = set(zip(dd.cocktail, dd.plate))
    assert got == want, (len(got), len(want))
    for a in list(paths) + ["background-blind", "additive x k", "additive"]:
        assert (dd.arm == a).sum() == len(want), a
    if devo_only:
        os.makedirs(f"{BG}/results/devo_only", exist_ok=True)
        dd.to_csv(f"{BG}/results/devo_only/scores_{tag}{suf}.csv", index=False)
    else:
        assert "STATE" in set(dd.arm), "final scores require STATE predictions"
        dd.to_csv(f"{BG}/results/scores_{tag}{suf}.csv", index=False)
    print(f"{tag} seed {seed}: {len(want)} wells; arms {sorted(dd.arm.unique())}")
    print(dd.groupby("arm")[["resp_r2", "delta_r"]].median().round(3).to_string())


if __name__ == "__main__":
    main()
