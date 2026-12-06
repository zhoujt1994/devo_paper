#!/usr/bin/env python
"""Mouse cortex: genes that change with time, by DESeq2 (step 1 of methods/3_07_asd_developmental_delay.md).

For each genotype (and wild type) and each pair of stages s < t: animals of that genotype at stage t against its animals at
stage s, all cells of an animal pooled (animals with at least 20 cells), design ~sex + arm where both arms hold both sexes,
else ~arm. The animals of two stages are different animals. log2FC = t over s. An existing output file is not recomputed.
The delay analysis (score_clockpred.py) reads the wild-type tables `<s>__<t>__WT.csv` of consecutive stages.

Inputs   SP.H/pseudobulk/<tag>_ALL_{counts,groups}.csv; configs/panel_human_mouse.tsv
Outputs  SP.H/deseq_time/<s>__<t>__<genotype>.csv (36 files)
Needs pydeseq2 (0.5.4 was used).
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "code"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "modules"))
import schwarz_paths as SP
import itertools, os
import numpy as np, pandas as pd
import deseq_util as D
H = str(SP.H); ST = ["cx_e14", "cx_p4", "cx_p14"]
os.makedirs(f"{H}/deseq_time", exist_ok=True)
CNT = {t: pd.read_csv(f"{H}/pseudobulk/{t}_ALL_counts.csv", index_col=0).T for t in ST}
INFO = {t: pd.read_csv(f"{H}/pseudobulk/{t}_ALL_groups.csv").set_index("group").loc[CNT[t].index] for t in ST}
genes = CNT[ST[0]].columns; assert all((CNT[t].columns == genes).all() for t in ST), "gene order differs between stages"
panel = set(pd.read_csv(SP.PANEL_MAP, sep="\t", header=None)[1].dropna().astype(str)); n = 0
for g in sorted(set(INFO["cx_p4"].genotype)):
    for s, t in itertools.combinations(ST, 2):
        out = f"{H}/deseq_time/{s}__{t}__{g.replace('/', '')}.csv"
        if os.path.exists(out):
            n += 1; continue
        a = INFO[s][(INFO[s].genotype == g) & (INFO[s].n_cells >= 20)]; b = INFO[t][(INFO[t].genotype == g) & (INFO[t].n_cells >= 20)]
        cnt = pd.concat([CNT[s].loc[a.index], CNT[t].loc[b.index]]); cnt.index = [f"S_{i}" for i in a.index] + [f"T_{i}" for i in b.index]
        meta = pd.DataFrame({"arm": ["S"] * len(a) + ["T"] * len(b), "sex": list(a.sex.astype(str)) + list(b.sex.astype(str))}, index=cnt.index)
        design = "~sex + arm" if meta.groupby("arm").sex.nunique().min() >= 2 else "~arm"
        r = D.run(cnt, meta, design, ("arm", "T", "S")); r["in_panel"] = r.index.isin(panel); r.to_csv(out); n += 1
        sig = r.padj < 0.05
        print(f"  {g} {s}->{t}: animals {len(a)}/{len(b)} {design}: padj<0.05 {int(sig.sum())} of {len(r)}; panel {int((sig & r.in_panel).sum())} of {int(r.in_panel.sum())}", flush=True)
assert n == 36, n
print("DESEQ_TIME_DONE")
