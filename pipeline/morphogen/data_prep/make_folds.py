#!/usr/bin/env python
"""Step 1 of methods/4a_04_morphogen_cross_validation.md: assignment of the 20 multi-factor factor sets to 5 folds (Figure S10C).

Inputs:  the metadata table; <work>/morphogen/morphogen/train_cocktails_from_train_zarr.txt (step 6 of methods/4a_01_morphogen_panels_design_and_split.md).
Outputs: <work>/morphogen/morph_cv/folds/fold_assignment.csv, factor_sets.csv, multi_wells.csv, fold_summary.csv.

Leave-factor-set-out folds for the Figure 4B morphogen benchmark.

POOL. Exactly the pool build_morphogen_zarr_v3.py splits:
cocktails present on a kept plate (p1,p3,p4,p5), i.e. 154 cocktails. CONTROL and every
single-factor cocktail (one non-zero factor among BMP4,CHIR,FGF8,RA,SHH,XAV; parsed with
panel_a_design_matrix.parse, which is what train_v3 uses) stay in training in every fold.
Every other cocktail (>=2 non-zero factors) is grouped by its factor SET and the sets are split
into 5 folds.

WELLS. A well is (cocktail, plate) with >= 40 cells on that plate (score_model_arms_v3.MIN_CELLS)
and with every one of its single-factor components measured on that plate (the scorer skips a
well whose additive prediction is None, score_model_arms_v3.py score_one). The test zarr keeps
min(400, n) cells per (cocktail, plate), so ">= 40 cells in the data" == ">= 40 rows in the test
adata".

BALANCE. Random search (seeded) over assignments of sets to folds, minimising
  sum_k (wells_k - W/5)^2 / (W/5)^2
  x W_WELLS
+ sum_k (FGF8_wells_k - W_FGF8/5)^2 / (W_FGF8/5)^2              x W_FGF8
+ sum_f sum_k (wells_with_factor_f_k - Wf/5)^2 / (Wf/5)^2      (f = 6 factors + "noFGF8")
+ W_MISS x (number of (fold, f) cells with zero wells)
Sets are indivisible, so perfect balance is impossible; the per-fold table is printed and saved.
"""
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1] / "lib"))
import mpaths as MP  # noqa: E402  (locations; also puts <repo>/code on sys.path)
import os
import sys

import numpy as np
import pandas as pd

F4 = MP.F4
sys.path.insert(0, MP.LIB)
sys.dont_write_bytecode = True
import panel_a_design_matrix as A          # noqa: E402

OUT = (MP.CV + "/folds")
META = MP.META
SAMPLE = {"iGlut_post_p1": "p1", "iGlut_post_p2": "p2", "iGlut_pre": "p3",
          "iGABA_post": "p4", "iGABA_pre": "p5"}
KEEP = ["p1", "p3", "p4", "p5"]
BG_OF = {"p1": "NGN2", "p3": "NGN2", "p4": "ASCL1", "p5": "ASCL1"}
NFOLD, MIN_CELLS, SEED = 5, 40, 0
W_WELLS, W_FGF8, W_MISS = 100.0, 20.0, 2.0   # weights: well-count balance, FGF8+/- balance, empty factor cells
DEPLOYED_TRAIN = (MP.M3 + "/"
                  "train_cocktails_from_train_zarr.txt")


def main():
    meta = pd.read_csv(META, index_col=0, usecols=lambda c: c in (
        "", "Unnamed: 0", "morphogen", "sample"))
    meta["plate"] = meta["sample"].map(SAMPLE)
    meta = meta[meta.plate.isin(KEEP)]
    n = meta.groupby(["morphogen", "plate"]).size()
    cks = sorted(meta.morphogen.unique())
    assert len(cks) == 154, len(cks)
    doses = pd.DataFrame([A.parse(c) for c in cks], index=cks)
    assert (doses["PM"] == 0).all()
    nz = (doses[A.FACTORS] > 0)
    nfac = nz.sum(1)
    singles = sorted(doses.index[nfac == 1])
    assert A.CONTROL in cks and nfac[A.CONTROL] == 0
    multi = sorted(doses.index[nfac >= 2])
    assert 1 + len(singles) + len(multi) == len(cks)
    fset = {c: "+".join(f for f in A.FACTORS if nz.loc[c, f]) for c in cks}

    # single-factor responses available per plate (needed for the additive null)
    single_key = set()
    for c in singles:
        f = [f for f in A.FACTORS if nz.loc[c, f]][0]
        for p in KEEP:
            if (c, p) in n.index:
                single_key.add((p, f"{f}_{doses.loc[c, f]:g}"))

    wells = []
    for c in multi:
        for p in KEEP:
            if (c, p) not in n.index:
                continue
            ks = [f"{f}_{doses.loc[c, f]:g}" for f in A.FACTORS if nz.loc[c, f]]
            add_ok = all((p, k) in single_key for k in ks)
            wells.append(dict(cocktail=c, plate=p, background=BG_OF[p], n_cells=int(n[(c, p)]),
                              factor_set=fset[c], additive_defined=add_ok,
                              scorable=bool(add_ok and n[(c, p)] >= MIN_CELLS)))
    wells = pd.DataFrame(wells)

    dep = set(open(DEPLOYED_TRAIN).read().split())
    print(f"pool {len(cks)}: control 1, singles {len(singles)}, multi {len(multi)}; "
          f"deployed train has {len(dep)} ({len(dep & set(multi))} multi)")
    sc = wells[wells.scorable]
    print(f"multi wells on kept plates {len(wells)}, scorable {len(sc)} "
          f"(cocktails {sc.cocktail.nunique()}); in deployed TEST: "
          f"{(~sc.cocktail.isin(dep)).sum()} wells / {sc.loc[~sc.cocktail.isin(dep), 'cocktail'].nunique()} cocktails")

    sets = sorted(set(fset[c] for c in multi))
    S = pd.DataFrame(index=sets)
    S["n_cocktails"] = pd.Series({s: sum(fset[c] == s for c in multi) for s in sets})
    S["n_wells"] = sc.groupby("factor_set").size().reindex(sets).fillna(0).astype(int)
    for f in A.FACTORS:
        S[f] = [f in s.split("+") for s in sets]
    S["noFGF8"] = ~S["FGF8"]
    print(f"{len(sets)} factor sets")
    print(S.sort_values("n_wells", ascending=False).to_string())

    W = S.n_wells.values.astype(float)
    cols = A.FACTORS + ["noFGF8"]
    M = S[cols].values.astype(float) * W[:, None]          # wells with factor f, per set
    tgtW = W.sum() / NFOLD
    tgtF = M.sum(0) / NFOLD

    def cost(a):
        wk = np.bincount(a, weights=W, minlength=NFOLD)
        fk = np.stack([np.bincount(a, weights=M[:, j], minlength=NFOLD) for j in range(M.shape[1])], 1)
        c1 = ((wk - tgtW) ** 2).sum() / tgtW ** 2
        c2 = (((fk - tgtF) ** 2) / np.maximum(tgtF, 1) ** 2).sum()
        # a fold with zero wells of a factor (or of FGF8-negative sets) is penalised
        # separately, so every factor is tested in every fold when the sets allow it
        miss = float((fk == 0).sum())
        jf = cols.index("FGF8")
        c3 = (fk[:, jf] - tgtF[jf]) ** 2 / tgtF[jf] ** 2
        return W_WELLS * c1 + W_FGF8 * c3.sum() + c2 + W_MISS * miss

    rng = np.random.default_rng(SEED)
    best, bc = None, np.inf
    for restart in range(400):
        a = rng.integers(0, NFOLD, len(sets))
        c = cost(a)
        improved = True
        while improved:                                   # greedy local search: move / swap
            improved = False
            for i in rng.permutation(len(sets)):
                for k in range(NFOLD):
                    if k == a[i]:
                        continue
                    b = a.copy(); b[i] = k
                    cb = cost(b)
                    if cb < c - 1e-12:
                        a, c, improved = b, cb, True
            for i in range(len(sets)):
                for j in range(i + 1, len(sets)):
                    if a[i] == a[j]:
                        continue
                    b = a.copy(); b[i], b[j] = a[j], a[i]
                    cb = cost(b)
                    if cb < c - 1e-12:
                        a, c, improved = b, cb, True
        if c < bc:
            best, bc = a.copy(), c
    S["fold"] = best
    print(f"best cost {bc:.4f}")

    os.makedirs(OUT, exist_ok=True)
    rows = []
    for c in sorted(cks):
        if c == A.CONTROL:
            role, fold = "control_always_train", -1
        elif c in singles:
            role, fold = "single_always_train", -1
        else:
            role, fold = "multi", int(S.loc[fset[c], "fold"])
        sw = sc[sc.cocktail == c]
        rows.append(dict(cocktail=c, factor_set=fset[c] if c != A.CONTROL else "none",
                         n_factors=int(nfac[c]), role=role, fold=fold,
                         in_deployed_train=c in dep, n_scorable_wells=len(sw),
                         scorable_plates=",".join(sw.plate)))
    fc = pd.DataFrame(rows)
    fc.to_csv(f"{OUT}/fold_assignment.csv", index=False)
    S.reset_index(names="factor_set").to_csv(f"{OUT}/factor_sets.csv", index=False)
    wells = wells.merge(fc[["cocktail", "fold"]], on="cocktail")
    wells.to_csv(f"{OUT}/multi_wells.csv", index=False)

    summ = []
    for k in range(NFOLD):
        s_k = S[S.fold == k]
        w_k = sc[sc.cocktail.isin(fc.cocktail[fc.fold == k])]
        d = dict(fold=k, n_sets=len(s_k), n_test_cocktails=int(s_k.n_cocktails.sum()),
                 n_test_wells=len(w_k),
                 n_test_wells_NGN2=int((w_k.background == "NGN2").sum()),
                 n_test_wells_ASCL1=int((w_k.background == "ASCL1").sum()),
                 n_train_multi_cocktails=int(len(multi) - s_k.n_cocktails.sum()),
                 n_test_in_deployed_train=int(fc[(fc.fold == k) & fc.in_deployed_train].shape[0]))
        for f in cols:
            d[f"wells_{f}"] = int((w_k.factor_set.map(S[f])).sum())
        d["sets"] = "; ".join(s_k.index)
        summ.append(d)
    summ = pd.DataFrame(summ)
    summ.to_csv(f"{OUT}/fold_summary.csv", index=False)
    print(summ.drop(columns="sets").to_string())
    for k in range(NFOLD):
        print(f"fold {k}: {summ.sets[k]}")


if __name__ == "__main__":
    main()
