#!/usr/bin/env python
"""Step 1 of methods/4a_03_morphogen_background_transfer.md: hold-out groups of the induction-background transfer (Figure S10B).

Inputs:  <work>/morphogen/morph_cv/folds/multi_wells.csv (step 1 of methods/4a_04_morphogen_cross_validation.md).
Outputs: <work>/morphogen/morph_bg/folds/bg_fold_assignment.csv, bg_fold_summary.csv.

Induction-background generalisation folds (morphogen counterpart of 'unseen cell line').

SHARED SET. Multi-factor cocktails (>=2 non-zero factors, parsed as in panel_a_design_matrix) on
the kept plates (p1,p3 = NGN2; p4,p5 = ASCL1) that have >= 1 SCORABLE well in EACH background.
Scorable = >= 40 cells on that plate and every single-factor component measured on that plate
(score_model_arms_v3 MIN_CELLS and the additive-is-None skip). Wells come from
morph_cv/folds/multi_wells.csv, which data_prep/make_folds.py builds from the same metadata.

FOLDS. The shared cocktails are split into 5 groups, stratified by FGF8 and balanced on the number
of scorable wells in both backgrounds (seeded random restarts). The SAME grouping is used for both
directions, so each shared cocktail is held out exactly once per direction.

Fold (direction d, k): test = (cocktail in group k, every plate of the TARGET background);
train = every other (cocktail, plate) group on the kept plates, which includes control and all
singles in both backgrounds, the group-k cocktails in the SOURCE background, and every other
multi-factor cocktail in both backgrounds.
"""
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1] / "lib"))
import mpaths as MP  # noqa: E402  (locations; also puts <repo>/code on sys.path)
import numpy as np
import pandas as pd

CV = MP.M
OUT = f"{CV}/morph_bg/folds"
NF, SEED = 5, 0
BG_PLATES = {"NGN2": ["p1", "p3"], "ASCL1": ["p4", "p5"]}

w = pd.read_csv(f"{CV}/morph_cv/folds/multi_wells.csv")
sc = w[w.scorable]
nb = sc.groupby(["cocktail", "background"]).size().unstack(fill_value=0)
present = w.groupby(["cocktail", "background"]).size().unstack(fill_value=0)
shared_any = present[(present.NGN2 > 0) & (present.ASCL1 > 0)].index
shared = nb[(nb.NGN2 > 0) & (nb.ASCL1 > 0)].index
print(f"multi-factor cocktails present in both backgrounds: {len(shared_any)}; "
      f"with >=1 scorable well in each: {len(shared)}")
print("excluded (present in both, not scorable in both):", sorted(set(shared_any) - set(shared)))
fs = w.drop_duplicates("cocktail").set_index("cocktail").factor_set
C = pd.DataFrame({"n_NGN2": nb.loc[shared, "NGN2"], "n_ASCL1": nb.loc[shared, "ASCL1"]})
C["FGF8"] = [("FGF8" in fs[c].split("+")) for c in C.index]
C["factor_set"] = [fs[c] for c in C.index]

rng = np.random.default_rng(SEED)
best, bc = None, np.inf
for _ in range(20000):
    a = np.empty(len(C), int)
    for flag in (True, False):                     # stratify by FGF8: deal round-robin
        idx = np.where(C.FGF8.values == flag)[0]
        idx = rng.permutation(idx)
        a[idx] = (np.arange(len(idx)) + rng.integers(NF)) % NF
    cost = 0.0
    for col in ("n_NGN2", "n_ASCL1"):
        t = np.bincount(a, weights=C[col].values, minlength=NF)
        cost += ((t - t.mean()) ** 2).sum() / t.mean() ** 2
    if cost < bc:
        best, bc = a.copy(), cost
C["group"] = best
C.index.name = "cocktail"
C.reset_index().to_csv(f"{OUT}/bg_fold_assignment.csv", index=False)

rows = []
for d, (src, tgt) in {"NGN2_to_ASCL1": ("NGN2", "ASCL1"),
                      "ASCL1_to_NGN2": ("ASCL1", "NGN2")}.items():
    for k in range(NF):
        g = C[C.group == k]
        tw = sc[sc.cocktail.isin(g.index) & (sc.background == tgt)]
        rows.append(dict(direction=d, fold=k, n_cocktails=len(g), n_FGF8_cocktails=int(g.FGF8.sum()),
                         n_test_wells=len(tw),
                         n_test_wells_FGF8=int(tw.cocktail.map(C.FGF8).sum()),
                         test_plates=",".join(sorted(tw.plate.unique()))))
S = pd.DataFrame(rows)
S.to_csv(f"{OUT}/bg_fold_summary.csv", index=False)
print(S.to_string(index=False))
print("total scorable target wells: NGN2", int(C.n_NGN2.sum()), " ASCL1", int(C.n_ASCL1.sum()),
      "| FGF8+ cocktails", int(C.FGF8.sum()), "of", len(C))
