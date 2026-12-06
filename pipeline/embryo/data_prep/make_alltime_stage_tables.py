#!/usr/bin/env python
"""Stage tables that carry the two extra mouse stage labels of the all-time-point zarr (step 2 of methods/2_03_embryo_conditions_and_training_data.md).

The OT builder (step 2 of methods/2_02_embryo_ot_trajectories.md) labels the mouse frames E8.5a and E8.5b as "embryonic day 8.5" and "embryonic day 8.55" (it formats the
stage time), while the stage tables of the package name them "embryonic day 8.5a" and "embryonic day 8.5b". The training launcher
therefore reads two extended tables in which both new labels are aliases of E8.5a:

  stage_U_label_v2_alltime.tsv       = stage_U_label_v2.tsv + rows "mouse_embryonic day 8.5" and "mouse_embryonic day 8.55", U = 0.38
  GPT_embeddings_stage_alltime.tsv   = GPT_embeddings_stage.tsv + the same two rows, both a copy of the row "mouse_embryonic day 8.5a"

Input   $DEVO_PAPER_WORK/embryo/datasets/stage_U_label_v2.tsv       (step 2 of methods/2_03_embryo_conditions_and_training_data.md)
        $DEVO_PAPER_WORK/embryo/datasets/GPT_embeddings_stage.tsv   (step 1 of methods/2_03_embryo_conditions_and_training_data.md)
Output  $DEVO_PAPER_WORK/embryo/datasets/stage_U_label_v2_alltime.tsv
        $DEVO_PAPER_WORK/embryo/datasets/GPT_embeddings_stage_alltime.tsv
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "code"))
from common.paths import WORK

import pandas as pd

DS = WORK / "embryo" / "datasets"
ALIASES = ("mouse_embryonic day 8.5", "mouse_embryonic day 8.55")
SOURCE = "mouse_embryonic day 8.5a"


def extend_text(src, dst):
    """Copy the table text unchanged and append one line per alias, each with the fields of the SOURCE row."""
    text = src.read_text()
    if not text.endswith("\n"):
        text += "\n"
    row = [ln for ln in text.splitlines() if ln.split("\t", 1)[0] == SOURCE]
    assert len(row) == 1, f"{src}: expected one row named {SOURCE!r}, found {len(row)}"
    fields = row[0].split("\t", 1)[1]
    dst.write_text(text + "".join(f"{a}\t{fields}\n" for a in ALIASES))
    print(f"wrote {dst}")


def extend_table(src, dst):
    """The same through pandas (the stored embedding table has the number format that pandas writes)."""
    t = pd.read_csv(src, sep="\t", index_col=0)
    for a in ALIASES:
        t.loc[a] = t.loc[SOURCE].values
    t.to_csv(dst, sep="\t")
    print(f"wrote {dst}: {t.shape}")


if __name__ == "__main__":
    extend_text(DS / "stage_U_label_v2.tsv", DS / "stage_U_label_v2_alltime.tsv")
    extend_table(DS / "GPT_embeddings_stage.tsv", DS / "GPT_embeddings_stage_alltime.tsv")
