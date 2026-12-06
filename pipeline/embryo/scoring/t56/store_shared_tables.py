#!/usr/bin/env python
"""Per-model score store for the tables of Tasks 3 to 7 (step 1 of methods/2_18_score_cache_and_benchmark_figures.md).

The scorers of Tasks 3 to 7 each write one table that holds all models (laststep_onestep_anova.csv, ct_alignment_*.csv,
fidelity_metrics_noclip.csv, pairwise_metrics_noclip.csv). `--split` copies every (model, pair) block of these tables into the
store, one file per model, in the layout that Tasks 1 and 2 use (eval_paths.STORE/<task>/<pair>/<model>.csv). `--collect`
rebuilds each table as the concatenation of its store files; a rebuild that would lose a model of the current table is refused.
No score is computed here. The rollout tables of Tasks 5 and 6 (ct_alignment*_rollout_*.csv) are not in the store.

    python store_shared_tables.py --split            # tables -> store
    python store_shared_tables.py --collect          # store -> tables
Run --split before --collect after a scoring step, otherwise --collect restores the older content of the store.

Inputs and outputs: the tables under eval_paths.T34, eval_paths.T56 and eval_paths.T7, and eval_paths.STORE.
"""
import argparse, glob, os, sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import eval_paths as P  # noqa: E402

STORE = str(P.STORE)

# task -> (table, pair column or None). `pair` is the column that makes a row unique together with `model`.
TABLES = {
    "T3T4":  (f"{P.T34}/laststep_onestep_anova.csv",          None),
    "T5":    (f"{P.T56}/ct_alignment_mouse.csv",              "pair"),
    "T5od":  (f"{P.T56}/ct_alignment_offdiag_mouse.csv",      "pair"),
    "T6":    (f"{P.T56}/ct_alignment_zebrafish.csv",          "pair"),
    "T6od":  (f"{P.T56}/ct_alignment_offdiag_zebrafish.csv",  "pair"),
    "T7fid": (f"{P.T7}/fidelity_metrics_noclip.csv",          "src"),
    "T7pair":(f"{P.T7}/pairwise_metrics_noclip.csv",          None),
}
SAFE = lambda s: str(s).replace("/", "-").replace(" ", "_")


def split():
    for task, (path, pcol) in TABLES.items():
        if not os.path.exists(path):
            print(f"  {task:7s} SKIP (absent) {os.path.basename(path)}"); continue
        d = pd.read_csv(path)
        if "model" not in d.columns:
            print(f"  {task:7s} SKIP (no `model` column)"); continue
        n = 0
        for (m, p), g in (d.groupby(["model", pcol]) if pcol and pcol in d.columns
                          else [((m, "all"), g) for m, g in d.groupby("model")]):
            out = os.path.join(STORE, task, SAFE(p)); os.makedirs(out, exist_ok=True)
            g.to_csv(os.path.join(out, f"{SAFE(m)}.csv"), index=False); n += 1
        print(f"  {task:7s} {len(d):6d} rows -> {n:4d} per-model files")


def collect():
    for task, (path, _) in TABLES.items():
        fs = sorted(glob.glob(os.path.join(STORE, task, "*", "*.csv")))
        if not fs:
            print(f"  {task:7s} SKIP (store empty)"); continue
        d = pd.concat([pd.read_csv(f) for f in fs], ignore_index=True)
        # a rebuilt table has to hold every model of the current table
        if os.path.exists(path):
            cur = pd.read_csv(path)
            lost = set(cur.model.astype(str)) - set(d.model.astype(str))
            if lost:
                print(f"  {task:7s} REFUSED -- rebuild would drop {len(lost)} models "
                      f"e.g. {sorted(lost)[:3]}"); continue
        d.to_csv(path, index=False)
        print(f"  {task:7s} {len(fs):4d} files -> {len(d):6d} rows  {os.path.basename(path)}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", action="store_true")
    ap.add_argument("--collect", action="store_true")
    a = ap.parse_args()
    if a.split:
        print("=== split: shared tables -> per-model store ==="); split()
    if a.collect:
        print("=== collect: per-model store -> shared tables ==="); collect()
    if not (a.split or a.collect):
        ap.error("nothing to do: pass --split and/or --collect")
