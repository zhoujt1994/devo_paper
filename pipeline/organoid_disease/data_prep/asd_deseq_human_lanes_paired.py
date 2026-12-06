#!/usr/bin/env python
"""Human organoid knockouts (Li 2023): pooled Autism effect by DESeq2 paired by sequencing lane (step 7 of methods/3_08_asd_token_effect.md).

Pseudobulks of the disease atlas over all cell types (build_disease_pseudobulk.py), publication "Li, 2023". In each lane the
cells of all knockouts are summed to one pseudobulk and the Control cells to another. Lanes with at least 100 control cells
and at least 100 knockout cells are kept. Design ~lane + arm, contrast knockout over control; all genes that pass
deseq_util.keep_genes are tested. The column `in_panel` marks the genes of the 1,925-gene panel.

Input    SP.DIS/disease_pseudobulk.h5ad; configs/panel_human_mouse.tsv
Output   SP.DIS/deseq_results/Autism_lanes_paired_min100__ALL.csv
Resources used: 8 CPUs, 16 GB requested, about 2 minutes. Needs pydeseq2 (0.5.4 was used).
"""
import sys
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "code"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "modules"))
import schwarz_paths as SP
import deseq_util as D

THR = 100
pb = ad.read_h5ad(SP.DIS / "disease_pseudobulk.h5ad"); o = pb.obs
li = o[(o["pub"] == "Li, 2023") & (o["ct"] == "ALL")].copy(); li["ko"] = ~li.arm.astype(str).str.startswith("Control")
t = li.groupby(["sample", "ko"], observed=True).n_cells.sum().unstack(fill_value=0); t.columns = ["control_cells", "knockout_cells"]
lanes = list(t.index[t.control_cells > 0])
X = lambda idx: np.asarray(pb[idx].X.sum(0)).ravel()
K = {l: X(li.index[(li["sample"] == l) & li.ko]) for l in t.index}; Cc = {l: X(li.index[(li["sample"] == l) & ~li.ko]) for l in lanes}
L = [l for l in lanes if t.control_cells[l] >= THR and t.knockout_cells[l] >= THR]
cnt = pd.DataFrame(np.array([K[l] for l in L] + [Cc[l] for l in L]), index=[f"d{i}" for i in range(len(L))] + [f"k{i}" for i in range(len(L))], columns=pb.var_names)
meta = pd.DataFrame({"arm": ["D"] * len(L) + ["K"] * len(L), "lane": [f"L{i}" for i in range(len(L))] * 2}, index=cnt.index)
r = D.run(cnt, meta, "~lane + arm", ("arm", "D", "K"))
panel = set(pd.read_csv(SP.PANEL_MAP, sep="\t", header=None)[0].astype(str))
r["in_panel"] = r.index.isin(panel)
out = SP.DIS / "deseq_results"; out.mkdir(parents=True, exist_ok=True)
r.to_csv(out / "Autism_lanes_paired_min100__ALL.csv")
print(f">= {THR} control cells: {len(L)} lanes, control cells {int(t.control_cells[L].sum())}; genes at padj<0.05: {int((r.padj < 0.05).sum())} of {len(r)}; "
      f"panel genes tested {int(r.in_panel.sum())}")
