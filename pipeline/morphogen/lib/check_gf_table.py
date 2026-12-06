"""Check of the condition table before a Devo run (helper script, called by the Devo launchers of steps 3 and 4 of methods/4a_02_morphogen_heldout_combinations.md, step 3 of methods/4a_03_morphogen_background_transfer.md, step 3 of methods/4a_04_morphogen_cross_validation.md, step 4 of methods/4a_06_morphogen_heldout_dose.md).

It exits with an error when DEVO_GF_EMBED_PATH is not set (the data loader of the Devo package would then read the
text-embedding table, which does not separate doses), when a cocktail of the training zarr has no row, when the
table does not separate cocktails, or when adding one morphogen moves the row less than a change to an unrelated
cocktail does.

Inputs:  the table named by DEVO_GF_EMBED_PATH; the training zarr named by GF_CHECK_ZARR (default: the deployed
         training zarr of step 6 of methods/4a_01_morphogen_panels_design_and_split.md).
Outputs: none (exit status).
"""
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1] / "lib"))
import mpaths as MP  # noqa: E402  (locations; also puts <repo>/code on sys.path)
import os
import sys

import numpy as np
import pandas as pd
import zarr

DATA = MP.DS
TRAIN = os.environ.get(
    "GF_CHECK_ZARR",
    f"{DATA}/devo_pretraining_sets/morphogen_train_sets2_panel1980_v3.zarr")
CONTROL = "BMP4_0ng/ml+CHIR_0.0uM+FGF8_0uM+PM_0uM+RA_0uM+SHH_0uM+XAV_0.0uM"
SHH15 = "BMP4_0ng/ml+CHIR_0.0uM+FGF8_0uM+PM_0uM+RA_0uM+SHH_15uM+XAV_0.0uM"
RA1 = "BMP4_0ng/ml+CHIR_0.0uM+FGF8_0uM+PM_0uM+RA_1uM+SHH_0uM+XAV_0.0uM"
MAX_MEDIAN_COS = 0.90       # the text table sits at 0.9826, the dose table at 0.4695


def main():
    path = os.environ.get("DEVO_GF_EMBED_PATH", "").strip()
    if not path:
        print("FAIL: DEVO_GF_EMBED_PATH is not set, so the dataloader would fall back to "
              "the GPT text table. See this file's docstring.", file=sys.stderr)
        return 1
    if not os.path.exists(path):
        print(f"FAIL: DEVO_GF_EMBED_PATH points at {path}, which does not exist",
              file=sys.stderr)
        return 1
    t = pd.read_csv(path, sep="\t", index_col=0)

    z = zarr.open(TRAIN, mode="r")
    gf = np.unique(np.char.decode(z["growth_factor"][:], "utf-8"))
    keys = [f"human_growth_factor_{c}" for c in gf]
    missing = [k for k in keys if k not in t.index]
    if missing:
        print(f"FAIL: {len(missing)} of {len(keys)} cocktails in {os.path.basename(TRAIN)} "
              f"have no row in {os.path.basename(path)}: {missing[:3]}", file=sys.stderr)
        return 1

    V = t.loc[keys].to_numpy(float)
    V = V / np.linalg.norm(V, axis=1, keepdims=True)
    cos = (V @ V.T)[np.triu_indices(len(V), 1)]
    med = float(np.median(cos))

    def c(a, b):
        x, y = (t.loc[f"human_growth_factor_{v}"].to_numpy(float) for v in (a, b))
        return float(x @ y / np.linalg.norm(x) / np.linalg.norm(y))

    one_morphogen = c(CONTROL, SHH15)          # adding SHH to nothing
    unrelated = c(SHH15, RA1)                  # two cocktails with nothing in common
    print(f"gf table {os.path.basename(path)} {t.shape}: {len(keys)} cocktails, "
          f"pairwise cosine median {med:.4f}")
    print(f"  adding one morphogen: {one_morphogen:.4f};  unrelated cocktails: "
          f"{unrelated:.4f}")
    if med > MAX_MEDIAN_COS:
        print(f"FAIL: median pairwise cosine {med:.4f} is above {MAX_MEDIAN_COS}. This table "
              f"does not separate cocktails; it is almost certainly the text table.",
              file=sys.stderr)
        return 1
    if one_morphogen <= unrelated:
        print(f"FAIL: adding one morphogen ({one_morphogen:.4f}) moves the vector no less "
              f"than swapping to an unrelated cocktail ({unrelated:.4f}).", file=sys.stderr)
        return 1
    print("  gf table OK")
    return 0


if __name__ == "__main__":
    sys.exit(main())
