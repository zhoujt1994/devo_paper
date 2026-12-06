"""Check of the zarrs of step 2 of methods/4a_04_morphogen_cross_validation.md: shapes, cocktail sets against the fold assignment,
and same-plate pairing, for every fold.

Inputs:  <work>/morphogen/morph_cv/folds/fold_assignment.csv, <work>/morphogen/morph_cv/data/fold<k>/*.zarr.
Outputs: none (prints; assertion errors on failure).
"""
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1] / "lib"))
import mpaths as MP  # noqa: E402  (locations; also puts <repo>/code on sys.path)
import sys, numpy as np, pandas as pd, zarr
CV = MP.CV
k = int(sys.argv[1])
fa = pd.read_csv(f"{CV}/folds/fold_assignment.csv")
CONTROL = "BMP4_0ng/ml+CHIR_0.0uM+FGF8_0uM+PM_0uM+RA_0uM+SHH_0uM+XAV_0.0uM"
for kind in ("train", "test"):
    z = zarr.open(f"{CV}/data/fold{k}/morphogen_{kind}_fold{k}.zarr", mode="r")
    v = z["video"]; gf = np.char.decode(z["growth_factor"][:], "utf-8")
    pl = np.char.decode(z["real_cell_type"][:], "utf-8")
    assert v.shape[0] == gf.shape[0] == pl.shape[0] and v.shape[1:] == (2, 1980), v.shape
    assert (pl[:, 0] == pl[:, 1]).all() and (gf[:, 0] == CONTROL).all()
    want = set(fa.cocktail[(fa.fold != k) if kind == "train" else (fa.fold == k)]) - {CONTROL}
    got = set(gf[:, 1])
    assert got == want, (kind, len(got), len(want))
    last = np.asarray(v[v.shape[0] - 1]); assert np.abs(last).sum() > 0, "last row empty"
    print(f"fold {k} {kind}: {v.shape} {len(got)} cocktails OK")
