"""Check of the zarrs of step 2 of methods/4a_03_morphogen_background_transfer.md: the held-out (cocktail, plate) groups are the test
set, they are absent from training, and the same cocktails are present in training on the plates of the source
background.

Inputs:  <work>/morphogen/morph_bg/folds/bg_fold_assignment.csv, <work>/morphogen/morph_bg/data/<DIR>_fold<k>/*.zarr. Arguments: DIR FOLD.
Outputs: none (prints; assertion errors on failure).
"""
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1] / "lib"))
import mpaths as MP  # noqa: E402  (locations; also puts <repo>/code on sys.path)
import sys
import numpy as np
import pandas as pd
import zarr

BG = MP.BG
CONTROL = "BMP4_0ng/ml+CHIR_0.0uM+FGF8_0uM+PM_0uM+RA_0uM+SHH_0uM+XAV_0.0uM"
d, k = sys.argv[1], int(sys.argv[2])
tgt = {"NGN2_to_ASCL1": {"p4", "p5"}, "ASCL1_to_NGN2": {"p1", "p3"}}[d]
fa = pd.read_csv(f"{BG}/folds/bg_fold_assignment.csv")
held = set(fa.cocktail[fa.group == k])
tag = f"{d}_fold{k}"
pairs = {}
for kind in ("train", "test"):
    z = zarr.open(f"{BG}/data/{tag}/morphogen_{kind}_{tag}.zarr", mode="r")
    v = z["video"]
    gf = np.char.decode(z["growth_factor"][:], "utf-8")
    pl = np.char.decode(z["real_cell_type"][:], "utf-8")
    assert v.shape[0] == gf.shape[0] and v.shape[1:] == (2, 1980), v.shape
    assert (pl[:, 0] == pl[:, 1]).all() and (gf[:, 0] == CONTROL).all()
    assert np.abs(np.asarray(v[v.shape[0] - 1])).sum() > 0
    pairs[kind] = set(zip(gf[:, 1], pl[:, 1]))
    print(f"{tag} {kind}: {v.shape}, {len(pairs[kind])} (cocktail, plate) groups")
te, tr = pairs["test"], pairs["train"]
assert {c for c, p in te} == held and all(p in tgt for c, p in te)
assert not (tr & {(c, p) for c in held for p in tgt})
assert {c for c, p in tr if c in held and p not in tgt} == held
print(f"{tag}: OK (test = {len(te)} held-out target wells; held-out cocktails in train on source plates)")
