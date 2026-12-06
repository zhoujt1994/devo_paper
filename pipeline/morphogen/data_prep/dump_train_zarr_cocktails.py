"""Step 6 of methods/4a_01_morphogen_panels_design_and_split.md: list of the 55 training cocktails of the deployed split, read from the
training zarr.

Inputs:  <work>/morphogen/datasets/devo_pretraining_sets/morphogen_train_sets2_panel1980_v3.zarr (step 6 of methods/4a_01_morphogen_panels_design_and_split.md).
Outputs: <work>/morphogen/morphogen/train_cocktails_from_train_zarr.txt (a copy is in pipeline/morphogen/configs/).
"""
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1] / "lib"))
import mpaths as MP  # noqa: E402  (locations; also puts <repo>/code on sys.path)
import zarr, numpy as np
D = MP.DS
OUT = MP.M3
r = zarr.open_group(f"{D}/devo_pretraining_sets/morphogen_train_sets2_panel1980_v3.zarr", mode="r")
g = r["growth_factor"][:]
g = np.char.decode(g.astype(bytes), "utf-8") if g.dtype.kind == "S" else g.astype(str)
u = sorted(set(g[:, 0]) | set(g[:, 1]))
assert len(u) == 55, len(u)
open(f"{OUT}/train_cocktails_from_train_zarr.txt", "w").write("\n".join(u))
print(len(u), "cocktails written")
