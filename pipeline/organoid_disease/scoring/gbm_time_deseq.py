#!/usr/bin/env python
"""Glioblastoma organoids: genes that change over culture time in all three patients (step 3 of methods/3_05_glioblastoma_organoids.md).

Jacob et al. 2019, the three patients with a week-2 and a week-24 sample (8165C, 8165PV, 8167). The six pseudobulk samples
(all cells of a patient at one time point) are tested with DESeq2, design ~patient + time, contrast week 24 against week 2.
Genes with fewer than 10 counts in total or with a zero count in more than half of the samples are not tested
(modules/deseq_util.py). The column `in_panel` marks the 1,925 panel genes.

Input    $DEVO_PAPER_WORK/organoid_disease/disease/disease_pseudobulk.h5ad   (step 2 of methods/3_05_glioblastoma_organoids.md)
Output   $DEVO_PAPER_WORK/organoid_disease/disease/deseq_results/Glioblastoma_time__ALL.csv
         (index gene; baseMean, log2FoldChange, lfcSE, stat, pvalue, padj, in_panel)

    python pipeline/organoid_disease/scoring/gbm_time_deseq.py
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import anndata as ad

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "code"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "modules"))
from common.paths import WORK

import disease_common as C
import deseq_util as D

H = WORK / "organoid_disease" / "disease"
genes = np.load(C.GENES, allow_pickle=True).astype(str)
a = ad.read_h5ad(f"{H}/disease_pseudobulk.h5ad"); o = a.obs
j = o[o["pub"].astype(str).str.contains("Jacob") & (o.ct == "ALL")]
PAT = {"8165C": "24wk", "8165PV": "24wk", "8167": "24wk"}
cnt = pd.DataFrame(a[j.index].X.toarray(), index=j["sample"].astype(str), columns=a.var_names)
rows = [f"{p}_{t}" for p in PAT for t in ("2wk", "24wk")]
meta = pd.DataFrame({"patient": [r.split("_")[0] for r in rows], "time": ["E" if r.endswith("2wk") else "L" for r in rows]}, index=rows)
meta["patient"] = "p" + meta["patient"]
res = D.run(cnt.loc[rows], meta, "~patient + time", ("time", "L", "E")); res["in_panel"] = res.index.isin(genes)
(H / "deseq_results").mkdir(parents=True, exist_ok=True)
res.to_csv(f"{H}/deseq_results/Glioblastoma_time__ALL.csv"); sig = res.padj < 0.05
print(f"consistent time genes over the 3 patients (week 2 -> week 24): {int(sig.sum())} of {len(res)}; in the panel {int((sig & res.in_panel).sum())}")
