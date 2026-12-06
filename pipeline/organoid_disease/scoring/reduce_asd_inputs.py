#!/usr/bin/env python
"""Tables of Figure 3F to 3I and S9D (folder source_data/organoid_disease/asd/) from the outputs of the ASD chain (step 8
of methods/3_08_asd_token_effect.md).

  panel_human_mouse.tsv         copy of configs/panel_human_mouse.tsv
  mouse_genotypes.txt           the 11 mutant genotypes of cells.npz
  mouse_cortex_axis.csv         radial glia-to-neuron axis: mean expression of the wild-type cortical-plate neurons minus mean
                                expression of the wild-type radial glia at E14.5 (cell types "Cortical Plate" and "RG"), per panel gene
  mouse_deseq/<stage>__<genotype>__ALL.csv   mouse DESeq2 tables (all cells), rows = mouse orthologs of the panel genes
  organoid_asd_deseq_paired.csv              human DESeq2 table paired by lane, rows = panel genes
  token_effects/*.npz           copies of the mean generated expression per stage and token: ASD token model
                                (preds2/v2u_schw2_xsp_s<seed>_step050000.npz) and control tokens (preds2x/xsp<TAG>_s<seed>.npz)
The figure script also reads GO_Biological_Process_2023.gmt (gene set library of Enrichr) from this folder; this step does not write it.

usage: reduce_asd_inputs.py [output folder]      default: source_data/organoid_disease/asd
Inputs   SP.H/build/cells.npz; SP.H/deseq_results/; SP.DIS/deseq_results/Autism_lanes_paired_min100__ALL.csv;
         SP.H/preds2/, SP.H/preds2x/; configs/panel_human_mouse.tsv
Resources: 1 CPU, about 1 minute, less than 4 GB.
"""
import glob
import os
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "code"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "modules"))
from common.paths import SRC
import schwarz_paths as SP

S = str(SP.H); O = sys.argv[1] if len(sys.argv) > 1 else str(SRC / "organoid_disease" / "asd")
os.makedirs(f"{O}/mouse_deseq", exist_ok=True); os.makedirs(f"{O}/token_effects", exist_ok=True)
pm = pd.read_csv(SP.PANEL_MAP, sep="\t", header=None, names=["human", "mouse"]); shutil.copy(SP.PANEL_MAP, O)
z = np.load(f"{S}/build/cells.npz", allow_pickle=False)
genos = sorted(set(z["genotype"]) - {"WT"}); open(f"{O}/mouse_genotypes.txt", "w").write("\n".join(genos) + "\n")
mean = lambda m: z["X"][m].astype(np.float64).mean(0); e = (z["tag"] == "cx_e14") & (z["genotype"] == "WT")
cp, rg = e & (z["ct"] == "Cortical Plate"), e & (z["ct"] == "RG")
axis = mean(cp) - mean(rg)
pd.DataFrame({"human": pm.human.values, "mouse": pm.mouse.values, "axis": axis}).to_csv(f"{O}/mouse_cortex_axis.csv", index=False, float_format="%.17g")
print("axis cells: cortical plate", int(cp.sum()), "radial glia", int(rg.sum()))
for s in ("cx_e14", "cx_p4", "cx_p14"):
    for g in genos:
        n = f"{s}__{g.replace('/', '')}__ALL.csv"; d = pd.read_csv(f"{S}/deseq_results/{n}", index_col=0)
        d.reindex(pd.unique(pm.mouse.values)).to_csv(f"{O}/mouse_deseq/{n}", float_format="%.17g")
hu = pd.read_csv(SP.DIS / "deseq_results" / "Autism_lanes_paired_min100__ALL.csv", index_col=0)
hu.reindex(pd.unique(pm.human.values)).to_csv(f"{O}/organoid_asd_deseq_paired.csv", float_format="%.17g")
files = sorted(glob.glob(f"{S}/preds2/v2u_schw2_xsp_s*_step050000.npz")) + sorted(glob.glob(f"{S}/preds2x/xsp*_s*.npz"))
assert len(files) == 12, f"expected 3 ASD token files and 9 control token files, found {len(files)}"
for f in files:
    shutil.copy(f, f"{O}/token_effects/")
print("ASD_TABLES_DONE", O)
