#!/usr/bin/env python
"""Tasks 5 and 6 scored on the transitions only (step 3 of methods/2_15_celltype_transitions.md).

row_r of compute_ct_transition.py compares, per source cell type, the predicted distribution over target cell types with that
of the optimal-transport coupling. Much of the coupling stays in the same cell type, so an exact copy of the source cells scores
high. Here the own cell type of each source row is removed from both distributions before scoring, so a copy has no mass left.
Rows are weighted by the real off-diagonal OT mass, a row that the model left empty scores 0, and the per-row Pearson r is
clipped at 0. od_row_r = od_cov_mass * od_r_on_cov. A row needs at least 4 remaining target types (MIN_COLS) and a pair needs
at least 4 scored source types (MIN_ROWS); pairs below that are dropped (mouse E4.5 to E5.25, zebrafish hpf4.3 to hpf4.8).

Reads only the matrices written by compute_ct_transition.py (no predictions).

Usage:   python offdiag_ct_alignment.py                              # one-step tables, both species
         CTMAP_OUT_SUFFIX=_rollout python offdiag_ct_alignment.py    # rollout tables
Inputs:  eval_paths.T56/ct_matrices<suffix>_<species>.npz
Outputs: eval_paths.T56/ct_alignment_offdiag<suffix>_<species>.csv
"""
import os, sys
from pathlib import Path

import numpy as np, pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import eval_paths as P  # noqa: E402

# same suffix rule as compute_ct_transition.py: the rollout variant has its own table
_SFX = os.environ.get("CTMAP_OUT_SUFFIX", "")
HERE = str(P.T56)


def rown(M):
    s = M.sum(1, keepdims=True)
    return M / np.where(s > 0, s, 1)


MIN_COLS = 4   # pearson on 2 points is always +-1, on 3 it is near-degenerate
MIN_ROWS = 4   # a pair scored on 1-3 source CTs is noise, not a measurement


def offdiag_score(O, M, sl, tl):
    """row_r / top1 after removal of the own column of each source cell type.

    A row is scored only if at least MIN_COLS target types remain after the diagonal is dropped (a correlation over 2 or 3
    points is degenerate).
    """
    Wt = O.sum(1)                      # real off-diagonal mass, not the model's
    Wt = Wt / max(Wt.sum(), 1e-9)
    rs, ws, oks, cov = [], [], [], []
    for i, c in enumerate(sl):
        j = tl.index(c) if c in tl else -1
        keep = [k for k in range(len(tl)) if k != j]
        if len(keep) < MIN_COLS:
            continue
        o, m = O[i, keep].astype(float), M[i, keep].astype(float)
        if o.sum() == 0:
            continue                       # coupling says this CT never leaves -> no signal
        o = o / o.sum()
        if o.std() == 0:
            continue
        # a row that the model left empty scores 0 at its full real weight (it is not skipped)
        if m.sum() == 0 or (m / m.sum()).std() == 0:
            rs.append(0.0); ws.append(Wt[i]); oks.append(False); cov.append(False); continue
        m = m / m.sum()
        # clipped at 0, as in the full-map metric: an anti-correlated row does not score below an empty row
        rs.append(max(float(np.corrcoef(m, o)[0, 1]), 0.0))
        ws.append(Wt[i]); oks.append(m.argmax() == o.argmax()); cov.append(True)
    if not rs:
        return np.nan, np.nan, 0, 0, np.nan, np.nan
    w = np.array(ws); w = w / max(w.sum(), 1e-9)
    rs, oks, cov = np.array(rs), np.array(oks), np.array(cov)
    od_cov = float(w[cov].sum())
    od_r_on_cov = float((rs[cov] * w[cov]).sum() / max(od_cov, 1e-9)) if cov.any() else np.nan
    # n_rows = every row with real off-diagonal mass, independent of the model; it gates MIN_ROWS.
    # n_covered (rows that the model populated) is reported separately.
    return (float(np.sum(rs * w)), float(np.sum(w[oks])), len(rs), int(cov.sum()), od_cov, od_r_on_cov)


for SP in ["mouse", "zebrafish"]:
    # no matrices for this species and mode: report and continue
    if not os.path.exists(f"{HERE}/ct_matrices{_SFX}_{SP}.npz"):
        print(f"SKIP empty: no ct_matrices{_SFX}_{SP}.npz"); continue
    z = np.load(f"{HERE}/ct_matrices{_SFX}_{SP}.npz", allow_pickle=True)
    pairs = sorted({k.split("|")[0] for k in z.files})
    rows, dropped = [], set()
    for p in pairs:
        O = z[f"{p}|OT"].astype(float)
        sl = [str(x) for x in z[f"{p}|labels_src"]]
        tl = [str(x) for x in z[f"{p}|labels_tgt"]]
        for k in z.files:
            if not k.startswith(f"{p}|"):
                continue
            lab = k.split("|", 1)[1]
            if lab in ("OT", "labels_src", "labels_tgt", "src_cent", "tgt_cent"):
                continue
            r, t1, n, ncov, ocov, orc = offdiag_score(O, z[k].astype(float), sl, tl)
            if n < MIN_ROWS:
                dropped.add((p, n))
                continue
            rows.append(dict(species=SP, pair=p, model=lab, n_rows=n, n_covered=ncov,
                             od_row_r=round(r, 4) if r == r else np.nan,
                             od_top1=round(t1, 4) if t1 == t1 else np.nan,
                             od_cov_mass=round(ocov, 4) if ocov == ocov else np.nan,
                             od_r_on_cov=round(orc, 4) if orc == orc else np.nan))
    t = pd.DataFrame(rows)
    t.to_csv(f"{HERE}/ct_alignment_offdiag{_SFX}_{SP}.csv", index=False)
    for pr, n in sorted(dropped):
        print(f"  DROPPED pair {pr}: only {n} scored source CTs (< MIN_ROWS={MIN_ROWS})")
    g = (t.groupby("model")[["od_row_r", "od_top1", "od_cov_mass", "od_r_on_cov"]]
          .mean().round(3).sort_values("od_row_r", ascending=False))
    print(f"\n=== T{'5' if SP == 'mouse' else '6'} {SP}: OFF-DIAGONAL (transitions only) ===")
    print(g.to_string())
    print(f"wrote ct_alignment_offdiag{_SFX}_{SP}.csv")
