#!/usr/bin/env python
"""Score tables of the ablation figures: the rows of the 54 ablation models (step 1 of methods/2_19_ablation.md).

Figures S7 and S8 read the score tables of Tasks 1 to 7 directly. This script writes, from the complete tables under
eval_paths.SCORES, the copies that the repository ships: only the rows of the models of the 18 bars x 3 seeds
(hoct_manifest.bars("dep")), and the list of the bars (ablation_arms.json). No value is changed.

Inputs   eval_paths.T12/ev_*.csv, eval_paths.T34/laststep_onestep_anova.csv, eval_paths.T56/ct_alignment*.csv,
         eval_paths.T7/{fidelity,pairwise}_metrics_noclip.csv
Output   <out>/ (default eval_paths.SCORES/ablation_scores)  ->  source_data/embryo/ablation_scores/

    python make_ablation_scores.py [--out DIR]
"""
import argparse
import glob
import json
import os
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import eval_paths as EP  # noqa: E402
import hoct_manifest as H  # noqa: E402

CT_TABLES = [f"ct_alignment{od}{rl}_{sp}.csv" for od in ("", "_offdiag") for rl in ("", "_rollout")
             for sp in ("mouse", "zebrafish")]

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(EP.SCORES / "ablation_scores"))
    a = ap.parse_args()
    out = EP.mkdir(a.out)
    arms = H.arms_json()
    json.dump(arms, open(out / "ablation_arms.json", "w"), indent=1)
    full = sorted({x for b in arms for x in b["tags"]["sub"]})          # names with the prefix v2u_
    short = sorted({x for b in arms for x in b["tags"]["t6"]})          # names without it
    # Tasks 1 and 2: the model column is the name, + `_zebra` for zebrafish, + `_rollout` for the rollout tables
    ev = set(full) | {f"{x}_zebra" for x in full}
    ev |= {f"{x}_rollout" for x in ev}
    n = 0
    for f in sorted(glob.glob(str(EP.T12 / "ev_*.csv"))):
        d = pd.read_csv(f)
        d[d.model.isin(ev)].to_csv(out / os.path.basename(f), index=False); n += 1
    d = pd.read_csv(EP.T34 / "laststep_onestep_anova.csv")
    d[d.model.isin(full)].to_csv(out / "laststep_onestep_anova.csv", index=False)
    for t in CT_TABLES:
        d = pd.read_csv(EP.T56 / t)
        d[d.model.isin(short)].to_csv(out / t, index=False)
    for t in ("fidelity_metrics_noclip.csv", "pairwise_metrics_noclip.csv"):
        d = pd.read_csv(EP.T7 / t)
        d[d.model.isin(short)].to_csv(out / t, index=False)
    print(f"wrote {n} ev tables, 1 Task 3/4 table, {len(CT_TABLES)} transition tables, 2 Task 7 tables, "
          f"ablation_arms.json ({len(arms)} bars, {len(full)} models) to {out}")
