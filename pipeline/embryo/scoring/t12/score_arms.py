#!/usr/bin/env python
"""Score Tasks 1 and 2 (one-step and rollout) for a roster of models and store the rows (step 3 of methods/2_06_expression_change_scores.md).

    python score_arms.py --task T1|T1roll|T2|T2roll --family devo|state|cellflow     # roster from scoring/manifest.py
    python score_arms.py --task T1 --models tag1,tag2                               # explicit prediction tags

For every held-out stage pair of the task the script calls analyze_comprehensive.py once with all tags of the roster and
splits the result into the per-model store (scores_store.py), one file per (task, target stage, model).

The store is keyed by the PREDICTION TAG, which is not always the model name: zebrafish predictions carry the infix
`_zebra`, and the rollout tasks score the tag with the suffix `_rollout` (the scorer then finds the model's own prediction of
the source stage and fills the *_gensrc columns). With --family the tags are derived from the manifest
(manifest.score_name); with --models the tags are used as given, which is how the floors and baselines are scored.

The rows of one model do not depend on which other models are scored in the same call, so the roster can be divided over
several calls. In the original runs the roster was divided over SLURM jobs, one per (stage pair, block of models).

Inputs:  eval_paths.PRED_ALL (link_predictions.py) and the inputs of analyze_comprehensive.py.
Outputs: eval_paths.STORE/<task>/<target>/<tag>.csv

resources used: CPU only, 64 GB requested per job in the original runs; measured peak memory 9.4 GB (pair E13.5:E12.5,
the largest stage pair) and 1.5 GB for the pairs E7.75:E7.5 and hpf12:hpf11.
"""
import argparse
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import eval_paths as P  # noqa: E402
import manifest as M  # noqa: E402

PAIRS = {"T1": M.MOUSE_PAIRS, "T1roll": M.MOUSE_PAIRS, "T2": M.ZEBRA_PAIRS, "T2roll": M.ZEBRA_PAIRS}
SPECIES = {"T1": "mouse", "T1roll": "mouse", "T2": "zebrafish", "T2roll": "zebrafish"}
FAMILIES = ("devo", "state", "cellflow")


def tags_for(task, family=None):
    """Prediction tags of the evaluated models of one family (or of all three) for one task."""
    base = task[:-4] if task.endswith("roll") else task
    out = []
    for m in M.MODELS:
        if m.get("family") not in FAMILIES or m.get("evaluated") is False:
            continue
        if family and m["family"] != family:
            continue
        if task.endswith("roll") and not m.get("rollout", True):
            continue                      # a model that declares no rollout has no *_rollout predictions
        t = M.score_name(m["name"], base)
        out.append(t + ("_rollout" if task.endswith("roll") else ""))
    return sorted(set(out))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", required=True, choices=list(PAIRS))
    ap.add_argument("--family", choices=FAMILIES)
    ap.add_argument("--models", default="", help="explicit prediction tags, comma separated")
    ap.add_argument("--pairs", default="", help="subset of target stages, comma separated (default: all of the task)")
    ap.add_argument("--min_real_src", type=int, default=30, help="passed to analyze_comprehensive.py")
    ap.add_argument("--min_gen_src", type=int, default=30, help="passed to analyze_comprehensive.py")
    ap.add_argument("--dry", action="store_true", help="print the roster and stop")
    a = ap.parse_args()

    tags = [t for t in a.models.split(",") if t] if a.models else tags_for(a.task, a.family)
    print(f"  {a.task}: {len(tags)} tag(s)")
    if a.dry or not tags:
        print("\n".join(tags))
        return
    only = {t for t in a.pairs.split(",") if t}
    for tgt, src in PAIRS[a.task]:
        if only and tgt not in only:
            continue
        with tempfile.TemporaryDirectory() as tmp:
            out = os.path.join(tmp, f"{a.task}_{tgt}.csv")
            subprocess.run([sys.executable, str(HERE / "analyze_comprehensive.py"),
                            "--predictions_dir", str(P.PRED_ALL), "--models", ",".join(tags),
                            "--species", SPECIES[a.task], "--pair", f"{tgt}:{src}",
                            "--cond_mode", "unknown", "--assign_space", "pca",
                            "--min_real_src", str(a.min_real_src), "--min_gen_src", str(a.min_gen_src),
                            "--out_csv", out], check=True)
            # A roster without predictions for this pair gives a csv without rows (or without columns).
            try:
                d = pd.read_csv(out) if os.path.getsize(out) else pd.DataFrame()
            except pd.errors.EmptyDataError:
                d = pd.DataFrame()
            if d.empty:
                print(f"  {tgt}: the scorer wrote no rows")
                continue
            subprocess.run([sys.executable, str(HERE / "scores_store.py"), "--task", a.task,
                            "--pair", tgt, "--split", out], check=True)
            print(f"  {tgt}: {d.model.nunique()} model(s) scored")


if __name__ == "__main__":
    main()
