"""Cells of the kept plates on the 1980-gene panel (helper module; imported as `B` by the scorers).

Reduced copy of a script that also drew a response panel: the drawing code and its scoring
are removed; the constants, `load_cells` and `mean_rows` are unchanged.

Inputs:  <work>/morphogen/datasets/morphogen_adata_panel1980_processed.h5ad (step 6 of methods/4a_01_morphogen_panels_design_and_split.md) and the metadata table.
Outputs: none (functions only).
"""
import os
import sys as _sys
from pathlib import Path as _Path

import h5py
import numpy as np
import pandas as pd
from scipy import sparse

_sys.path.insert(0, str(_Path(__file__).resolve().parent))
import mpaths as MP                                    # noqa: E402
import panel_a_design_matrix as A                       # noqa: E402

DATA = MP.DS
H5 = f"{DATA}/morphogen_adata_panel1980_processed.h5ad"
META = MP.META
CONTROL = A.CONTROL
KEEP = [p.strip() for p in os.environ.get("PLATES", "p1,p3,p4,p5").split(",") if p.strip()]
TOP_N, MIN_CELLS, SEED = 50, 40, 0
BG_OF = {"p1": "NGN2", "p2": "NGN2", "p3": "NGN2", "p4": "ASCL1", "p5": "ASCL1"}
SAMPLE = {"iGlut_post_p1": "p1", "iGlut_post_p2": "p2", "iGlut_pre": "p3",
          "iGABA_post": "p4", "iGABA_pre": "p5"}


def load_cells():
    """Per-cell log1p on the 1980 panel, with the cocktail and plate of every cell."""
    meta = pd.read_csv(META, index_col=0, usecols=lambda c: c in (
        "", "Unnamed: 0", "morphogen", "sample"))
    with h5py.File(H5, "r") as f:
        assert (meta.index.values.astype(str) == f["obs/_index"][:].astype(str)).all(), \
            "the metadata table and the h5ad are not row aligned"
        n, g = f["X"].attrs["shape"]
        X = sparse.csr_matrix((f["X/data"][:], f["X/indices"][:], f["X/indptr"][:]),
                              shape=(int(n), int(g)))
    plate = meta["sample"].map(SAMPLE).to_numpy()
    keep = np.isin(plate, KEEP)
    return X[keep].tocsr(), meta["morphogen"].to_numpy()[keep], plate[keep]


def mean_rows(X, rows):
    return np.asarray(X[rows].mean(0)).ravel()
