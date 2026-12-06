"""Reader of the score cache of the embryo benchmark (source_data/embryo/model_cache/).

The cache holds one csv per (model, task group). Every row is ONE data point of one metric:

    model, category, mode, task, metric, column, key, point, value, resolution

`column` names the metric (for example `Task1_1step_perCT_delta`), `point` identifies the data point (a held-out
stage, a stage x cell type pair, a stage pair, a training seed or a specified fate, depending on the metric) and
`mode` is the conditioning mode in which the model was run (`dep` for the Devo models, `any` for methods without
modes). `INDEX.csv` lists the files. Task groups: g1_T1T5 (mouse, Tasks 1 and 5), g2_T2T6 (zebrafish, Tasks 2 and
6), g3_T3T4 (Tasks 3 and 4), g4_T7 (Task 7).
"""
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common.paths import SRC

CACHE = SRC / "embryo" / "model_cache"


def index():
    return pd.read_csv(CACHE / "INDEX.csv")


def load(models=None, mode=None, group=None):
    """Rows of the cache for a list of models (default: all), one conditioning mode and one task group.

    A model that is asked for and is absent from the cache is an error. With `mode`, rows of methods that have
    no conditioning mode (`any`) are kept, so that the baselines stay in every comparison.
    """
    idx = index()
    if group:
        idx = idx[idx["group"] == group]
    if models is not None:
        miss = [m for m in models if m not in set(idx["model"])]
        if miss:
            sys.exit("not in the score cache: " + ", ".join(map(repr, miss)))
        idx = idx[idx["model"].isin(models)]
    df = pd.concat([pd.read_csv(CACHE / f) for f in idx["file"]], ignore_index=True)
    if mode:
        df = df[(df["mode"] == mode) | (df["mode"] == "any")]
    return df
