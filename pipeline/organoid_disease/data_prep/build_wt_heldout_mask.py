#!/usr/bin/env python
"""Mask of the withheld wild-type animals (step 4 of methods/3_06_asd_mouse_cortex_data.md).

One wild-type animal per stage was drawn by build_schwarz.py (build/heldout_animals.json). Its nuclei are the source cells of
the token inference (gen_schwarz2.py, gen_xdis.py). In the working tree this mask is written by the first lines of a larger
script that also builds mouse mutant pairs; no model of the paper reads those pairs, so only the mask is kept here.

Inputs   SP.H/build/cells.npz, SP.H/build/heldout_animals.json (build_schwarz.py)
Output   SP.H/build/wt_heldout_mask.npy (boolean, one value per nucleus of cells.npz)
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "code"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "modules"))
import schwarz_paths as SP

H = str(SP.H)
STAGES = {"cx_e14": "embryonic day 14.5", "cx_p4": "postnatal day 4", "cx_p14": "postnatal day 14"}
z = np.load(f"{H}/build/cells.npz", allow_pickle=False)
tag, geno, samp = z["tag"], z["genotype"], z["sample"]
held = json.load(open(f"{H}/build/heldout_animals.json"))
wt_held = np.zeros(len(tag), bool)
for t in STAGES:
    wt_held |= (tag == t) & (geno == "WT") & (samp == held[f"{t}|WT"])
np.save(f"{H}/build/wt_heldout_mask.npy", wt_held)
print("withheld wild-type nuclei", int(wt_held.sum()), {t: int((wt_held & (tag == t)).sum()) for t in STAGES})
