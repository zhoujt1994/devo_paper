#!/usr/bin/env python
"""Cells per species and stage of the three embryo atlases (step 4 of methods/2_01_embryo_atlases_and_gene_panel.md).

The cell metadata tables `<species>_meta.csv` (one row per cell, column `stage`) are written by the notebooks
`notebook/01c-1.prep_train_data_<species>.ipynb` of the Devo package (step 3 of methods/2_01_embryo_atlases_and_gene_panel.md). This script counts the rows per stage and writes the
table that Figure S1 draws. Mouse stage labels are shortened ("embryonic day 7.25" becomes "E7.25"). Mouse E8.5b is not in the
mouse metadata table and is therefore not counted (the 1,760,998 cells of the atlas do not include it).

Input   $DEVO_PAPER_WORK/embryo/datasets/{zebrafish,human,mouse}_meta.csv
Output  source_data/embryo/atlas_cell_counts.csv   (species, stage, n_cells; chronological order within each species)
        written to $DEVO_PAPER_WORK/embryo/atlas_cell_counts.csv unless --inplace is given
"""
import argparse
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "code"))
from common.paths import SRC, WORK

import pandas as pd

DS = WORK / "embryo" / "datasets"


def stage_time(label):
    """Numeric time of a stage label, for sorting: first number in the label (hours, embryonic day or Carnegie stage)."""
    return float(re.search(r"\d+(\.\d+)?", label).group(0))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--inplace", action="store_true", help="write source_data/embryo/atlas_cell_counts.csv")
    args = ap.parse_args()
    rows = []
    for species in ("zebrafish", "human", "mouse"):
        meta = pd.read_csv(DS / f"{species}_meta.csv", index_col=0, low_memory=False)
        counts = meta["stage"].astype(str).value_counts()
        for label in sorted(counts.index, key=stage_time):
            name = label.replace("embryonic day ", "E") if species == "mouse" else label
            rows.append((species, name, int(counts[label])))
    table = pd.DataFrame(rows, columns=["species", "stage", "n_cells"])
    out = (SRC / "embryo" if args.inplace else WORK / "embryo") / "atlas_cell_counts.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(out, index=False)
    print(f"wrote {out}: {len(table)} rows, {table.n_cells.sum()} cells")


if __name__ == "__main__":
    main()
