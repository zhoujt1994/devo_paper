#!/usr/bin/env python
"""One-hot replacement tables for the stage, species and cell type text embeddings (step 3 of methods/2_03_embryo_conditions_and_training_data.md).

The ablation arms `stage1h`, `species1h` and `gf1h` of Figures S7 and S8 replace one text-embedding table by a table that keeps the
identity of every label and removes its meaning: same row labels, same 3,072 columns, row i is 1 in column i and 0 elsewhere.

Input   $DEVO_PAPER_WORK/embryo/datasets/GPT_embeddings_{stage,species,growth_factor}.tsv   (step 1 of methods/2_03_embryo_conditions_and_training_data.md)
Output  $DEVO_PAPER_WORK/embryo/datasets/onehot_embeddings_{stage,species,growth_factor}.tsv
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "code"))
from common.paths import WORK

import numpy as np
import pandas as pd

DS = WORK / "embryo" / "datasets"

if __name__ == "__main__":
    for key in ("stage", "species", "growth_factor"):
        g = pd.read_csv(DS / f"GPT_embeddings_{key}.tsv", sep="\t", index_col=0)
        assert len(g) <= g.shape[1], f"{key}: {len(g)} labels do not fit in {g.shape[1]} columns"
        v = np.zeros(g.shape, dtype=np.float64)
        v[np.arange(len(g)), np.arange(len(g))] = 1.0
        out = DS / f"onehot_embeddings_{key}.tsv"
        pd.DataFrame(v, index=g.index, columns=g.columns).to_csv(out, sep="\t")
        print(f"wrote {out}: {g.shape}")
