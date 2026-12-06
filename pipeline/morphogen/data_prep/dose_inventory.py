#!/usr/bin/env python
"""Step 1 of methods/4a_06_morphogen_heldout_dose.md: number of wells and cells per (factor, dose level) on the kept plates
p1, p3, p4 and p5. The three unseen-dose cases of Figure S10F (SHH 150, RA 100, SHH 500) were chosen from this table;
no later script reads it.

The pool is the set of cocktails that lib/build_morphogen_zarr_v3.py splits. A cocktail is parsed with A.parse; a
factor is present when its dose is above 0. A well is a (cocktail, plate) group with at least 40 cells.

Inputs:  the metadata table.
Outputs: <work>/morphogen/morph_dose/cases/wells_all.csv and inventory.csv.
"""
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1] / "lib"))
import mpaths as MP  # noqa: E402  (locations; also puts <repo>/code on sys.path)
import sys
sys.dont_write_bytecode = True
import numpy as np, pandas as pd
sys.path.insert(0, MP.LIB)
import panel_a_design_matrix as A
META = MP.META
SAMPLE = {"iGlut_post_p1": "p1", "iGlut_post_p2": "p2", "iGlut_pre": "p3", "iGABA_post": "p4", "iGABA_pre": "p5"}
BG = {"p1": "NGN2", "p3": "NGN2", "p4": "ASCL1", "p5": "ASCL1"}
KEEP = ["p1", "p3", "p4", "p5"]
OUT = (MP.DOSE + "/cases")
m = pd.read_csv(META, index_col=0, usecols=lambda c: c in ("", "Unnamed: 0", "morphogen", "sample"))
m["plate"] = m["sample"].map(SAMPLE)
m = m[m.plate.isin(KEEP)]
w = m.groupby(["morphogen", "plate"]).size().rename("n_cells").reset_index()
w = w.rename(columns={"morphogen": "cocktail"})
cks = sorted(w.cocktail.unique())
print("cocktails on kept plates:", len(cks))
D = pd.DataFrame([A.parse(c) for c in cks], index=cks)[A.FACTORS]
nz = (D > 0).sum(1)
w["n_factors"] = w.cocktail.map(nz)
w["background"] = w.plate.map(BG)
for f in A.FACTORS:
    w[f] = w.cocktail.map(D[f])
w.to_csv(f"{OUT}/wells_all.csv", index=False)
rows = []
for f in A.FACTORS:
    lv = sorted(D.loc[D[f] > 0, f].unique())
    for i, l in enumerate(lv):
        ck = D.index[D[f] == l]
        ww = w[w.cocktail.isin(ck) & (w.n_cells >= 40)]
        sing = ww[ww.n_factors == 1]
        rows.append(dict(factor=f, level=l, level_idx=f"{i+1}/{len(lv)}",
                         interior=(0 < i < len(lv) - 1), top=(i == len(lv) - 1),
                         n_cocktails=len(ck), n_cocktails_ge40=ww.cocktail.nunique(),
                         n_wells_ge40=len(ww), n_single_wells=len(sing),
                         single_plates=",".join(sorted(sing.plate)),
                         n_multi_wells=int((ww.n_factors > 1).sum()),
                         NGN2=int((ww.background == "NGN2").sum()), ASCL1=int((ww.background == "ASCL1").sum()),
                         partner_sets=";".join(sorted({"+".join(g for g in A.FACTORS if D.loc[c, g] > 0) for c in ww.cocktail.unique()}))))
inv = pd.DataFrame(rows)
inv.to_csv(f"{OUT}/inventory.csv", index=False)
pd.set_option("display.width", 250); pd.set_option("display.max_colwidth", 80)
print(inv.to_string(index=False))
# singles per factor/plate
s = w[(w.n_factors == 1)].copy()
s["factor"] = [next(f for f in A.FACTORS if r[f] > 0) for _, r in s.iterrows()]
s["dose"] = [r[r["factor"]] for _, r in s.iterrows()]
print(s.pivot_table(index=["factor", "dose"], columns="plate", values="n_cells", aggfunc="sum").to_string())
