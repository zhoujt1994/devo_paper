#!/usr/bin/env python
"""Per-model store of the Task 1 and 2 scores: one file per (task, pair, model) (steps 3 to 5 of methods/2_06_expression_change_scores.md).

The scorer writes one csv that holds exactly the models it was given. The store keeps the rows of every model in its own
file, so that scoring a subset of the models never removes the rows of the others, and the combined table of a stage pair is
the concatenation of the files of that pair.

Layout:  eval_paths.STORE/<task>/<pair>/<model>.csv     task = T1, T1roll, T2, T2roll; pair = target stage

    python scores_store.py --task T1 --pair E8.25 --split scored.csv     # scored csv (ONE target stage) -> per-model files
    python scores_store.py --task T1 --pair E8.25 --collect ev_mouse_E8.25.csv   # per-model files -> combined csv

Inputs:  --split: a csv of analyze_comprehensive.py or score_bulk_baselines.py that holds one target stage.
Outputs: --collect: the combined table, files in name order of the models, columns in order of first appearance
         (eval_paths.T12/ev_{mouse,mouseroll,zebra,zebraroll}_<target>.csv in the pipeline).
"""
import argparse
import glob
import os
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import eval_paths as P  # noqa: E402

STORE = str(P.STORE)


def _dir(task, pair):
    d = os.path.join(STORE, task, pair)
    os.makedirs(d, exist_ok=True)
    return d


def split(task, pair, csv):
    # The scorer writes an empty file when it scores nothing; this is "no rows", not an error.
    if os.path.getsize(csv) == 0:
        print(f"  {csv} is empty -- nothing to split"); return
    try:
        d = pd.read_csv(csv)
    except pd.errors.EmptyDataError:
        print(f"  {csv} has no columns -- nothing to split"); return
    # One file per model is written into the <task>/<pair> folder without a filter on the target, so a csv with several
    # targets would put all of them into every pair. Such a csv is refused; filter it to one target first.
    if "target" in d.columns and str(pair) != "all":
        other = sorted(set(d["target"].astype(str)) - {str(pair)})
        if other:
            raise SystemExit(
                f"scores_store --split: csv for {task}/{pair} also contains target(s) {other}. "
                f"Filter the csv to one target before splitting.")
    n = 0
    for m, g in d.groupby("model"):
        g.to_csv(os.path.join(_dir(task, pair), f"{m}.csv"), index=False)
        n += 1
    print(f"  split {len(d)} rows into {n} per-model files under {task}/{pair}")


def collect(task, pair, dest):
    fs = sorted(glob.glob(os.path.join(_dir(task, pair), "*.csv")))
    if not fs:
        raise SystemExit(f"no per-model scores under {task}/{pair}")
    frames = []
    for f in fs:
        if os.path.getsize(f) == 0:
            continue
        try:
            frames.append(pd.read_csv(f))
        except pd.errors.EmptyDataError:
            continue
    if not frames:
        raise SystemExit(f"all per-model files under {task}/{pair} are empty")
    d = pd.concat(frames, ignore_index=True)
    os.makedirs(os.path.dirname(os.path.abspath(dest)), exist_ok=True)
    d.to_csv(dest, index=False)
    print(f"  collected {len(fs)} models / {len(d)} rows -> {os.path.basename(dest)}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", required=True)
    ap.add_argument("--pair", required=True)
    ap.add_argument("--split")
    ap.add_argument("--collect")
    a = ap.parse_args()
    if a.split:
        split(a.task, a.pair, a.split)
    elif a.collect:
        collect(a.task, a.pair, a.collect)
    else:
        ap.error("pass --split or --collect")
