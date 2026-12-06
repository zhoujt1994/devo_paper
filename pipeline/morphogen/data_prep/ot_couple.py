#!/usr/bin/env python
"""Step 1 of methods/4a_02_morphogen_heldout_combinations.md: entropic OT pairing between control and treated cells of the deployed split.
Run with ott-jax 0.6.0 on CPU.

Inputs:  <work>/morphogen/ot_pairing/morph/data/prep.npz (step 8, MODE=prep), the metadata table.
Outputs: MODE=scan: <work>/morphogen/ot_pairing/morph/logs/ot_eps_scan.csv; MODE=draw: data/ot_choice.npz, data/ot_group_stats.csv.
Environment: MODE=scan|draw, EPS (the paper uses 0.02), EPS_LIST, SCAN_GROUPS.

Per (cocktail x plate) training group: balanced Sinkhorn between the plate's control subsample
(<=2000, uniform weights) and ALL the group's treated cells (uniform weights), cost = squared
Euclidean in the plate's PCA(50) space (build_morph_pairs.py MODE=prep), divided by its mean.
Each training row keeps its treated cell t (identical to the random arm) and draws its control
from t's column of the coupling, P[:, t] / sum.

MODE=scan : eps in EPS_LIST on SCAN_GROUPS groups -> logs/ot_eps_scan.csv
            (per treated cell: entropy H of its column, effective partners exp(H); uniform = n_ctrl)
MODE=draw : EPS=<eps> on every group -> data/ot_choice.npz + data/ot_group_stats.csv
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
HERE = MP.OTM
MODE = os.environ["MODE"]
P = np.load(f"{HERE}/data/prep.npz")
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


# group -> full treated row set: rows of the processed matrix with this cocktail on this plate.
# prep stores only treated rows pooled per plate, so rebuild ti from the obs labels.
import sys
sys.dont_write_bytecode = True
meta = pd.read_csv(MP.META,
                   index_col=0, usecols=lambda c: c in ("", "Unnamed: 0", "morphogen", "sample"))
SAMPLE = {"iGlut_post_p1": "p1", "iGlut_post_p2": "p2", "iGlut_pre": "p3",
          "iGABA_post": "p4", "iGABA_pre": "p5"}
pl = meta["sample"].map(SAMPLE).to_numpy()
keep = np.isin(pl, ["p1", "p3", "p4", "p5"])
mk = meta["morphogen"].astype(str).to_numpy()[keep]
plk = pl[keep]
TI = [np.where((mk == gc[g]) & (plk == gp[g]))[0] for g in range(len(gc))]
# every row's treated pick must be inside its group's ti (checks the reconstruction)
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
    pd.DataFrame(rows).to_csv(f"{HERE}/logs/ot_eps_scan.csv", index=False)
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
    np.savez(f"{HERE}/data/ot_choice.npz", row_t=tt, row_c_ot=c_ot, eps=eps)
    s = pd.DataFrame(stats)
    s.to_csv(f"{HERE}/data/ot_group_stats.csv", index=False)
    print(s[["eff_partners_median", "n_unique_sources", "exp_cost_ot"]].describe().to_string())
    print(f"all converged: {s.converged.all()} ({(~s.converged).sum()} not)")
    print("DRAW_DONE eps", eps)
