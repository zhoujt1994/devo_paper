#!/usr/bin/env python
"""Unified score cache: one schema for every model, one file per (model, task group) (step 4 of methods/2_18_score_cache_and_benchmark_figures.md).

    <cache>/<group>/<safe_model>.csv     model category mode task metric column key point value resolution
    <cache>/INDEX.csv                    one line per file

Every row is one data point of one metric. Task groups: g1_T1T5 (mouse: Tasks 1 and 5), g2_T2T6 (zebrafish: Tasks 2 and
6), g3_T3T4, g4_T7. `resolution` is "point" when the data points are known and "agg" when only one value per cell exists.
A metric that a model cannot have is absent; it never becomes 0.

Devo models: for both conditioning modes (dep, both) and every bar of hoct_manifest.bars(mode, cache=True), the data
points of score_parts.parts(). Comparison methods: the records of make_baseline_pertask.build(points=True), mode "any".

Inputs   the score tables of Tasks 1 to 7 (see score_parts.py and make_baseline_pertask.py)
Output   eval_paths.MODEL_CACHE/  ->  source_data/embryo/model_cache/ (read by Figures 2B, 2C, 2F, S2, S4)

    python build_model_cache.py              # all models
    python build_model_cache.py --only ctrl  # models whose label contains the string; merged into the existing index
"""
import argparse
import glob as _glob
import os
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import score_parts as P  # noqa: E402
import make_baseline_pertask as B  # noqa: E402
import eval_paths as EP  # noqa: E402
import hoct_manifest as H  # noqa: E402

CACHE = str(EP.MODEL_CACHE)
COLS = ["model", "category", "mode", "task", "metric", "column", "key", "point", "value", "resolution"]

# task -> group; a task that is absent here stops the build
GROUP = {"Task 1": "g1_T1T5", "Task 5": "g1_T1T5", "Task 2": "g2_T2T6", "Task 6": "g2_T2T6",
         "Task 3": "g3_T3T4", "Task 4": "g3_T3T4", "Task 7": "g4_T7"}
GROUPS = ["g1_T1T5", "g2_T2T6", "g3_T3T4", "g4_T7"]


def group_of(task):
    t = " ".join(str(task).split()[:2])
    if t not in GROUP:
        sys.exit(f"task {task!r} maps to no group -- update GROUP in build_model_cache.py")
    return GROUP[t]


def safe(name):
    """Model label -> file name."""
    return re.sub(r"[^A-Za-z0-9]+", "_", name).strip("_")


def arm_records(only=None):
    """Devo models: one record per data point and conditioning mode."""
    for mode in H.MODES:
        P._C.clear()
        for lab, tags, forced, ov in H.bars(mode, cache=True):
            if only and only not in lab:
                continue
            for task, items in P.TASKS:
                for key, mlab in items:
                    c = B.colname(task, mlab)
                    v = [x for x in P.parts(tags, key) if x == x]
                    for i, x in enumerate(v):
                        yield dict(model=lab, category="devo", mode=mode,
                                   task=task.split("  ")[0], metric=mlab, column=c, key=key,
                                   point=i, value=float(x), resolution="point")


def baseline_records(only=None):
    """Comparison methods: no conditioning mode, so mode = "any"."""
    out, pts = B.build(points=True)
    cat = dict(zip(out["baseline"], out["category"]))
    lookup = {}
    for task, items in P.TASKS:
        for key, mlab in items:
            lookup[B.colname(task, mlab)] = (task.split("  ")[0], mlab)
    for r in pts.itertuples():
        if only and only not in r.model:
            continue
        task, mlab = lookup.get(r.column, ("", ""))
        yield dict(model=r.model, category=cat.get(r.model, "baseline"), mode="any",
                   task=task, metric=mlab, column=r.column, key=r.key,
                   point=r.point, value=r.value, resolution=r.resolution)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default=None)
    a = ap.parse_args()
    os.makedirs(CACHE, exist_ok=True)

    df = pd.DataFrame(list(arm_records(a.only)) + list(baseline_records(a.only)), columns=COLS)
    if df.empty:
        sys.exit("no records -- refusing to write an empty cache")

    df["group"] = df["task"].map(group_of)
    seen = {}
    for m in df["model"].unique():
        s = safe(m)
        if s in seen:
            sys.exit(f"model id collision: {m!r} and {seen[s]!r} both -> {s}")
        seen[s] = m
    for (m, grp), g in df.groupby(["model", "group"]):
        d = os.path.join(CACHE, grp)
        os.makedirs(d, exist_ok=True)
        g.drop(columns=["group"]).to_csv(os.path.join(d, safe(m) + ".csv"),
                                         index=False, float_format="%.6f")

    # the index is written last, so that a partial run cannot list a model that it did not write
    idx = (df.groupby(["model", "category", "group"])
             .agg(n_rows=("value", "size"), n_columns=("column", "nunique"),
                  n_modes=("mode", "nunique"),
                  agg_only=("resolution", lambda s: (s == "agg").all()))
             .reset_index())
    idx["file"] = idx.apply(lambda r: os.path.join(r["group"], safe(r["model"]) + ".csv"), axis=1)
    _ip = os.path.join(CACHE, "INDEX.csv")
    if a.only and os.path.exists(_ip):      # --only: merge into the existing index
        _old = pd.read_csv(_ip)
        idx = pd.concat([_old[~_old.set_index(["model", "group"]).index.isin(idx.set_index(["model", "group"]).index)], idx], ignore_index=True)
    idx.to_csv(_ip, index=False)

    # This script writes files and never deletes one: a file of a model that is no longer built stays on disk. Such files
    # are reported here; they are absent from INDEX.csv, and the readers of the cache go through INDEX.csv.
    _want = set(idx["file"])
    _have = {os.path.relpath(f, CACHE) for f in _glob.glob(os.path.join(CACHE, "*", "*.csv"))}
    _orphan = sorted(_have - _want)
    if _orphan and not a.only:
        print(f"  !! {len(_orphan)} cache file(s) on disk that this build did not write:")
        for _o in _orphan:
            print(f"       {_o}")
    print(f"model_cache/: {idx['model'].nunique()} models x {idx['group'].nunique()} groups, "
          f"{len(idx)} files, {len(df)} rows")
    piv = idx.pivot_table(index="model", columns="group", values="n_columns", aggfunc="sum")
    for g in GROUPS:
        if g not in piv:
            piv[g] = np.nan
    print("  cols per (model, group):")
    print(piv[GROUPS].fillna(0).astype(int).to_string())
