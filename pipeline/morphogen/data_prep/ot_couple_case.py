#!/usr/bin/env python
"""Step 2 of methods/4a_06_morphogen_heldout_dose.md (OT draw of one unseen-dose case). Run with ott-jax 0.6.0 on CPU.

Same computation as data_prep/ot_couple.py (MODE=draw): per (cocktail, plate) training group, balanced Sinkhorn
between the control subsample of the plate (at most 2,000 cells, uniform weights) and all treated cells of the group
(uniform weights); cost = squared Euclidean distance in the PCA(50) space of the plate, divided by its mean; every
training row keeps its treated cell and draws its control from the column of that cell (rng 20261116). The treated
sets of the groups are read from rows_random.npz of the case.

Inputs:  <work>/morphogen/morph_dose/data/<tag>/prep.npz, rows_random.npz.
Outputs: <work>/morphogen/morph_dose/data/<tag>/ot_choice.npz, ot_group_stats.csv.
Environment: CASE=<FACTOR>:<level>, MODE=draw, EPS (the paper uses 0.02).
"""
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1] / "lib"))
import mpaths as MP  # noqa: E402  (locations; also puts <repo>/code on sys.path)
import os
import time
import numpy as np
import pandas as pd
import jax
import jax.numpy as jnp
from ott.geometry import geometry
from ott.problems.linear import linear_problem
from ott.solvers.linear import sinkhorn

jax.config.update("jax_enable_x64", False)
_F, _L = os.environ["CASE"].split(":")
HERE = (MP.DOSE + "/data/") + f"{_F.lower()}{float(_L):g}"
MODE = os.environ["MODE"]
P = np.load(f"{HERE}/prep.npz")
rg, cr, tt = P["row_group"], P["row_c_rand"], P["row_t"]
gc, gp = P["group_cocktail"], P["group_plate"]


def coupling(g, eps):
    p = gp[g]
    cpc, crows = P[f"{p}_ctrl_pc"], P[f"{p}_ctrl_rows"]
    trows_all, tpc_all = P[f"{p}_treat_rows"], P[f"{p}_treat_pc"]
    # treated cells of this group = the unique treated rows its training rows can draw from;
    # the group's full treated set ti is recovered from prep (all rows of this cocktail on p)
    ti = np.unique(TI[g])
    pos = np.searchsorted(trows_all, ti)
    assert np.array_equal(trows_all[pos], ti)
    tpc = tpc_all[pos]
    C = ((cpc[:, None, :] - tpc[None, :, :]) ** 2).sum(-1)
    C = C / C.mean()
    geom = geometry.Geometry(cost_matrix=jnp.asarray(C), epsilon=eps)
    prob = linear_problem.LinearProblem(geom)
    out = sinkhorn.Sinkhorn(max_iterations=20000, threshold=1e-4, lse_mode=True)(prob)
    M = np.asarray(out.matrix, dtype=np.float64)
    M = np.clip(M, 0, None)
    col = M / M.sum(0, keepdims=True)                      # conditional over controls, per treated
    H = -(np.where(col > 0, col * np.log(np.where(col > 0, col, 1)), 0)).sum(0)
    return dict(ti=ti, crows=crows, col=col, H=H, converged=bool(out.converged),
                n_iter=int(np.sum(np.asarray(out.errors) > -1)), C=C)


_R = np.load(f"{HERE}/rows_random.npz")
assert np.array_equal(_R["t"], tt) and np.array_equal(_R["g"], rg)
TI = [_R["ti_cat"][_R["ti_off"][g]:_R["ti_off"][g + 1]] for g in range(len(gc))]
for g in range(len(gc)):
    assert np.isin(tt[rg == g], TI[g]).all(), g

if MODE == "scan":
    eps_list = [float(x) for x in os.environ.get("EPS_LIST", "0.005,0.01,0.02,0.05,0.1").split(",")]
    rng = np.random.default_rng(0)
    gs = sorted(rng.choice(len(gc), size=int(os.environ.get("SCAN_GROUPS", "8")), replace=False))
    rows = []
    for g in gs:
        for e in eps_list:
            t0 = time.time()
            r = coupling(g, e)
            effp = np.exp(r["H"])
            # expected cost of the drawn partner vs uniform partner (mean-normalised cost)
            ec = (r["col"] * r["C"]).sum(0).mean()
            rows.append(dict(group=g, cocktail=gc[g], plate=gp[g], n_ctrl=len(r["crows"]),
                             n_treat=len(r["ti"]), eps=e, converged=r["converged"],
                             eff_partners_median=np.median(effp), eff_partners_mean=effp.mean(),
                             eff_frac_of_uniform=np.median(effp) / len(r["crows"]),
                             H_median=np.median(r["H"]), H_uniform=np.log(len(r["crows"])),
                             exp_cost_ot=ec, exp_cost_uniform=r["C"].mean(),
                             sec=time.time() - t0))
            print(rows[-1], flush=True)
    pd.DataFrame(rows).to_csv(f"{HERE}/ot_eps_scan.csv", index=False)
    print("SCAN_DONE")
else:
    eps = float(os.environ["EPS"])
    rng = np.random.default_rng(20261116)
    c_ot = np.full(len(tt), -1, dtype=np.int64)
    stats = []
    t0 = time.time()
    for g in range(len(gc)):
        r = coupling(g, eps)
        idx = np.where(rg == g)[0]
        pos = np.searchsorted(r["ti"], tt[idx])
        cum = np.cumsum(r["col"], axis=0)
        u = rng.random(len(idx))
        k = np.array([min(np.searchsorted(cum[:, j], uu * cum[-1, j]), cum.shape[0] - 1)
                      for j, uu in zip(pos, u)])
        c_ot[idx] = r["crows"][k]
        effp = np.exp(r["H"])
        stats.append(dict(group=g, cocktail=gc[g], plate=gp[g], n_ctrl=len(r["crows"]),
                          n_treat=len(r["ti"]), n_rows=len(idx), converged=r["converged"],
                          eff_partners_median=np.median(effp), eff_partners_p10=np.quantile(effp, .1),
                          eff_partners_p90=np.quantile(effp, .9),
                          H_median=np.median(r["H"]), H_uniform=np.log(len(r["crows"])),
                          exp_cost_ot=(r["col"] * r["C"]).sum(0).mean(),
                          n_unique_sources=len(np.unique(c_ot[idx]))))
        if g % 10 == 0:
            print(f"group {g}/{len(gc)} {time.time() - t0:.0f}s {stats[-1]}", flush=True)
    assert (c_ot >= 0).all()
    np.savez(f"{HERE}/ot_choice.npz", row_t=tt, row_c_ot=c_ot, eps=eps)
    s = pd.DataFrame(stats)
    s.to_csv(f"{HERE}/ot_group_stats.csv", index=False)
    print(s[["eff_partners_median", "n_unique_sources", "exp_cost_ot"]].describe().to_string())
    print(f"all converged: {s.converged.all()} ({(~s.converged).sum()} not)")
    print("DRAW_DONE eps", eps)
