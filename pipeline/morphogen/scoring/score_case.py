#!/usr/bin/env python
"""Step 6 of methods/4a_06_morphogen_heldout_dose.md: scores of one unseen-dose case.

Inputs:  <work>/morphogen/morph_dose/devo/results_mdo_<tag>_<gene|lat>_s<seed>/<table|cont|soft>/ (step 4 of methods/4a_06_morphogen_heldout_dose.md),
         <work>/morphogen/morph_dose/state/<tag>_s42/pred/ (step 5 of methods/4a_06_morphogen_heldout_dose.md), the processed matrix of step 6 of methods/4a_01_morphogen_panels_design_and_split.md.
Outputs: <work>/morphogen/morph_dose/results/scores_<tag>.csv (stored under source_data/morphogen/morph_dose/results/) and wells_<tag>.csv.
Environment: CASE=<FACTOR>:<level>.

Score one leave-one-DOSE-out case (morph_dose) with the Figure 4B scorer logic.

COPY of scoring/score_fold.py (validated there to reproduce all 1,134 rows of design/panelB_model_arms.csv):
score_arrays() is unchanged (score_model_arms_v3.score_one body; RAW convention, no floor/rescale; resp_r2 on the
top-50 |true_A| genes vs half B, delta_r on the top-50 |true_A - add| genes, wells = (cocktail, plate) >= 40 cells),
except that the arm dict is built by the caller, because the baselines here differ:

  singles   : ONLY training singles (the held-out single at dose L is not in training).
  additive  : sum of training single responses on the well's plate; the held-out factor F at dose L enters as the
              single response INTERPOLATED linearly in log10 dose between the nearest lower and nearest higher
              training single doses of F on that plate; if L is above every training dose on that plate, linear
              EXTRAPOLATION in log10 dose from the two highest training doses on that plate; if only one training
              dose of F exists on that plate, that single (constant). `add_mode` records which, per well.
              This additive is also the reference `add` that delta_r is measured against.
  additive x k  : k * additive, k fitted (as build_nulls) on the case's TRAINING multi-factor cocktails with exact
              training singles.
  additive (nearest dose): additive with F's single taken at the nearest training dose in log10 (ties: mean of both).
  nearest-dose copy: the measured response (all cells) of the SAME cocktail with F at the nearest training dose in
              log10 on the same plate (>= 40 cells there); ties: mean of both; if absent, the next nearest; else NaN.
  Linear    : build_linear (per-plate OLS on raw doses, intercept dropped) refitted on the case's training cocktails.
  train-mean, copy control, ceiling: as score_fold.
  additive (ORACLE single): additive with the TRUE held-out single response (all cells) -- NOT deployable, reported
              only to show what the interpolation costs; for single-factor test wells it is the answer itself.

MODELS: every Devo run (ARM gene|lat x SEED x gf variant table|cont|soft) and STATE, scored on the same cells with
the same half split; asserts identical true/ctrl matrices, cocktail sets and identical baseline rows across models.
Env: CASE=<F>:<l>. Writes results/scores_<tag>.csv and results/wells_<tag>.csv.
"""
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1] / "lib"))
import mpaths as MP  # noqa: E402  (locations; also puts <repo>/code on sys.path)
import os, sys, glob
sys.dont_write_bytecode = True
import anndata as ad
import numpy as np
import pandas as pd
F4 = MP.F4
MD = MP.DOSE
sys.path.insert(0, MP.LIB)
import panel_a_design_matrix as A        # noqa: E402
import panel_b_unseen_combo_v3 as B      # noqa: E402
import score_model_arms_v3 as SC         # noqa: E402

CF, CL = os.environ["CASE"].split(":"); CL = float(CL)
TAG = f"{CF.lower()}{CL:g}"
D = f"{MD}/data/{TAG}"
lg = np.log10


def build_nulls_for(train_set, test_set):
    X, cocktail, plate = B.load_cells()
    cks = sorted(set(cocktail))
    doses = pd.DataFrame([A.parse(c) for c in cks], index=cks)
    nz = (doses[A.FACTORS] > 0).sum(1)
    train = set(train_set)
    assert A.CONTROL in train and train <= set(cks) and not (train & set(test_set))
    assert all(doses.loc[c, CF] != CL for c in train)
    singles = sorted(c for c in train if nz[c] == 1)
    rows_of = {}
    for i, (c, p) in enumerate(zip(cocktail, plate)):
        rows_of.setdefault((c, p), []).append(i)
    rows_of = {k: np.asarray(v) for k, v in rows_of.items()}
    ctrl = {p: rows_of[(A.CONTROL, p)] for p in B.KEEP}

    def act(c):
        return {f: float(doses.loc[c, f]) for f in A.FACTORS if doses.loc[c, f] > 0}

    def resp(c, p):
        return B.mean_rows(X, rows_of[(c, p)]) - B.mean_rows(X, ctrl[p])

    single = {}           # (plate, factor) -> {dose: response}, training singles only
    for c in singles:
        a = act(c); f = next(iter(a))
        for p in B.KEEP:
            if (c, p) in rows_of:
                single.setdefault((p, f), {})[a[f]] = resp(c, p)

    def f_single(p, d, how):
        """response of the held-out factor CF at dose d on plate p, from training singles."""
        av = single.get((p, CF), {})
        ds = sorted(av)
        if not ds:
            return None, "none"
        if how == "nearest":
            dist = {x: abs(lg(x) - lg(d)) for x in ds}
            m = min(dist.values())
            near = [x for x in ds if np.isclose(dist[x], m)]
            return np.mean([av[x] for x in near], axis=0), "nearest"
        lo = [x for x in ds if x < d]; hi = [x for x in ds if x > d]
        if lo and hi:
            a, b = lo[-1], hi[0]; w = (lg(d) - lg(a)) / (lg(b) - lg(a))
            return (1 - w) * av[a] + w * av[b], "interp"
        side = lo if lo else hi
        if len(side) >= 2:
            a, b = (side[-2], side[-1]) if lo else (side[1], side[0])   # the two nearest on that side
            w = (lg(d) - lg(a)) / (lg(b) - lg(a))
            return (1 - w) * av[a] + w * av[b], "extrap"
        return av[side[0]], "nearest-only"

    def additive_how(c, p, how):
        a = act(c); parts = []; mode = "exact"
        for f, d in a.items():
            if f == CF and d == CL:
                if how == "oracle":
                    sc = next((s for s in cks if nz[s] == 1 and doses.loc[s, CF] == CL), None)
                    if sc is None or (sc, p) not in rows_of:
                        return None, "none"
                    parts.append(resp(sc, p)); mode = "oracle"
                else:
                    r, mode = f_single(p, d, how)
                    if r is None:
                        return None, "none"
                    parts.append(r)
            else:
                if d not in single.get((p, f), {}):
                    return None, "none"
                parts.append(single[(p, f)][d])
        return np.sum(parts, axis=0), mode

    train_mu = {p: np.mean([resp(c, p) for c in train if c != A.CONTROL and (c, p) in rows_of], axis=0)
                for p in B.KEEP}
    num = den = 0.0; n_fit = 0
    for c in train:
        if c == A.CONTROL or len(act(c)) < 2:
            continue
        for p in B.KEEP:
            if (c, p) not in rows_of or len(rows_of[(c, p)]) < SC.MIN_CELLS:
                continue
            t_, (a_, _) = resp(c, p), additive_how(c, p, "interp")
            if a_ is None:
                continue
            sel = np.argsort(-np.abs(t_))[:SC.TOP_N]
            num += float(a_[sel] @ t_[sel]); den += float(a_[sel] @ a_[sel]); n_fit += 1
    k_sat = num / den
    print(f"nulls built: global saturation k = {k_sat:.4f} from {n_fit} training points", flush=True)
    linear = SC.build_linear(X, rows_of, ctrl, doses, train, cks)
    tr_levels = sorted({doses.loc[c, CF] for c in train} - {0.0})

    def nearest_copy(c, p):
        base = {f: float(doses.loc[c, f]) for f in A.FACTORS}
        cand = sorted(tr_levels, key=lambda x: abs(lg(x) - lg(CL)))
        dists = sorted({round(abs(lg(x) - lg(CL)), 9) for x in cand})
        for dd in dists:
            got = []
            for x in [x for x in cand if np.isclose(abs(lg(x) - lg(CL)), dd)]:
                tgt = dict(base); tgt[CF] = x
                m = [k for k in cks if all(doses.loc[k, f] == tgt[f] for f in A.FACTORS)]
                if m and (m[0], p) in rows_of and len(rows_of[(m[0], p)]) >= SC.MIN_CELLS and m[0] in train:
                    got.append((x, resp(m[0], p)))
            if got:
                return np.mean([g for _, g in got], axis=0), "+".join(f"{x:g}" for x, _ in got)
        return None, ""
    return dict(additive_how=additive_how, train_mu=train_mu, k_sat=k_sat, linear=linear,
                nearest_copy=nearest_copy, n_kfit=n_fit, act=act)


def score_arrays(Xg, Xt, Xc, cond, plate, label, N, extra=None):
    """score_fold.score_arrays body; arms built from N (see module docstring)."""
    r2, pear = SC.r2, SC.pear
    rng = np.random.default_rng(SC.SEED)
    rows, wells = [], []
    for (cc, pp), idx in pd.Series(range(len(cond))).groupby([cond, plate]):
        idx = np.asarray(idx)
        if len(idx) < SC.MIN_CELLS:
            continue
        add, mode = N["additive_how"](cc, pp, "interp")
        if add is None:
            continue
        iA, iB = np.array_split(rng.permutation(idx), 2)
        true_A = Xt[iA].mean(0) - Xc[iA].mean(0)
        true_B = Xt[iB].mean(0) - Xc[iB].mean(0)
        gen_B = Xg[iB].mean(0) - Xc[iB].mean(0)
        int_A, int_B = true_A - add, true_B - add
        sel = np.argsort(-np.abs(true_A))[:SC.TOP_N]
        selI = np.argsort(-np.abs(int_A))[:SC.TOP_N]
        if label is None:          # baseline pass
            near, _ = N["additive_how"](cc, pp, "nearest")
            orac, _ = N["additive_how"](cc, pp, "oracle")
            ncp, ncp_d = N["nearest_copy"](cc, pp)
            arms = {"additive x k": N["k_sat"] * add, "additive": add, "additive (nearest dose)": near,
                    "nearest-dose copy": ncp, "Linear": N["linear"]("Linear", cc, pp),
                    "train-mean": N["train_mu"][pp], "copy control": np.zeros_like(add), "ceiling": true_A,
                    "additive (ORACLE single)": orac}
            wells.append(dict(cocktail=cc, plate=pp, background=B.BG_OF[pp], n_cells=len(idx),
                              n_factors=len(N["act"](cc)), add_mode=mode, nearest_copy_dose=ncp_d))
        else:
            arms = {label: gen_B}
        arms = {k: v for k, v in arms.items() if v is not None}
        for name, pred in arms.items():
            rows.append(dict(arm=name, cocktail=cc, plate=pp, background=B.BG_OF[pp], n_cells=len(idx),
                             resp_r2=r2(true_B[sel], pred[sel]), resp_r=pear(pred[sel], true_B[sel]),
                             delta_r=pear(pred[selI] - add[selI], int_B[selI]),
                             delta_r2=r2(int_B[selI], pred[selI] - add[selI])))
    return pd.DataFrame(rows), pd.DataFrame(wells)


def load3(path):
    g, t, c = (ad.read_h5ad(f"{path}/morphogen_test_{n}_adata.h5ad") for n in ("generated", "true", "ctrl"))
    Xg, Xt, Xc = SC.dense(g), SC.dense(t), SC.dense(c)
    assert Xg.shape == Xt.shape == Xc.shape, path
    cond = t.obs["condition"].astype(str).to_numpy()
    plate = t.obs["real_cell_type"].astype(str).to_numpy()
    assert (plate == c.obs["real_cell_type"].astype(str).to_numpy()).all(), path
    assert np.isfinite(Xg).all(), f"{path}: non-finite generated values"
    return Xg, Xt, Xc, cond, plate


def main():
    train = open(f"{D}/train_cocktails.txt").read().split()
    test = open(f"{D}/test_cocktails.txt").read().split()
    N = build_nulls_for(train, test)
    runs = []
    for arm in ("gene", "lat"):
        for seed in (42, 7, 13):
            for v in ("table", "cont", "soft"):
                runs.append((f"Devo {arm} s{seed} {v}", f"{MD}/devo/results_mdo_{TAG}_{arm}_s{seed}/{v}",
                             "Devo", arm, seed, v))
    for seed in (42,):
        runs.append((f"STATE s{seed}", f"{MD}/state/{TAG}_s{seed}/pred", "STATE", "state", seed, "cont-dose"))
    have = [r for r in runs if os.path.exists(f"{r[1]}/morphogen_test_ctrl_adata.h5ad")]
    miss = [r[0] for r in runs if r not in have]
    print(f"{len(have)}/{len(runs)} runs present; missing: {miss}", flush=True)
    if os.environ.get("REQUIRE_ALL", "1") == "1":
        assert not miss, f"missing runs: {miss}"
    out, ref, base = [], None, None
    for label, path, model, arm, seed, v in have:
        Xg, Xt, Xc, cond, plate = load3(path)
        assert set(cond) == set(test), f"{label}: test cocktails != case test set"
        if ref is None:
            ref = (Xt, Xc, cond, plate)
            base, wells = score_arrays(Xg, Xt, Xc, cond, plate, None, N)
            base[["model", "recipe", "seed", "variant"]] = ["baseline", "", -1, ""]
            out.append(base)
        else:
            assert np.array_equal(ref[2], cond) and np.array_equal(ref[3], plate)
            assert np.allclose(ref[0], Xt) and np.allclose(ref[1], Xc), f"{label}: true/ctrl differ"
        df, _ = score_arrays(Xg, Xt, Xc, cond, plate, label, N)
        df[["model", "recipe", "seed", "variant"]] = [model, arm, seed, v]
        out.append(df)
        print(f"  {label}: median resp_r2 {df.resp_r2.median():.3f} delta_r {df.delta_r.median():.3f}", flush=True)
    d = pd.concat(out, ignore_index=True)
    d.insert(0, "case", f"{CF}:{CL:g}")
    d["k_sat"] = N["k_sat"]
    nw = len(wells)
    assert nw == wells[["cocktail", "plate"]].drop_duplicates().shape[0]
    for lab in [r[0] for r in have]:
        assert (d.arm == lab).sum() == nw, lab
    for a in ("additive", "additive x k", "Linear", "train-mean", "copy control", "ceiling", "additive (nearest dose)"):
        assert (d.arm == a).sum() == nw, a
    os.makedirs(f"{MD}/results", exist_ok=True)
    d.to_csv(f"{MD}/results/scores_{TAG}.csv", index=False)
    wells.to_csv(f"{MD}/results/wells_{TAG}.csv", index=False)
    print(f"case {TAG}: {nw} wells scored; k = {N['k_sat']:.4f}; add_mode {wells.add_mode.value_counts().to_dict()}; "
          f"nearest-dose copy available {int((wells.nearest_copy_dose != '').sum())}")
    print(d.groupby("arm")[["resp_r2", "delta_r"]].median().round(3).to_string())
    print("SCORE_DONE", TAG)


if __name__ == "__main__":
    main()
