#!/usr/bin/env python
"""Per-model copies of the Task 3/4 rows of the CellFlow and STATE models (step 3 of methods/2_18_score_cache_and_benchmark_figures.md).

make_baseline_pertask.py reads the Task 3 and 4 values of a CellFlow or STATE model from
eval_paths.T34/per_arm/<model>/laststep_onestep_anova.csv, a copy of the row of that model in the complete table
eval_paths.T34/laststep_onestep_anova.csv. This script writes these copies. It computes nothing.

The default list holds 15 models: the nine CellFlow models and the STATE models state_{expr,se}_nc_tgt{,_s1,_s2}.
--with_balanced also writes the copies of the three species-balanced STATE models (state_expr_nc_tgt_bal*), which give
the values of the row "STATE-expr (rp)". The cache of source_data/embryo/model_cache/ is built with --with_balanced
(run_eval.sh passes it).

Input    eval_paths.T34/laststep_onestep_anova.csv
Output   eval_paths.T34/per_arm/<model>/laststep_onestep_anova.csv

    python fan_out_t34.py [--with_balanced]
"""
import argparse
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import eval_paths as EP  # noqa: E402

ARMS = ([f"cf_{sp}_alnu_s{s}_it180000" for sp in ("gene", "pca", "vae") for s in (0, 1, 2)]
        + [f"state_{v}_nc_tgt{x}" for v in ("expr", "se") for x in ("", "_s1", "_s2")])
BALANCED = [f"state_expr_nc_tgt_bal{x}" for x in ("", "_s1", "_s2")]

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--with_balanced", action="store_true")
    a = ap.parse_args()
    ls = pd.read_csv(EP.T34 / "laststep_onestep_anova.csv")
    n = 0
    for arm in ARMS + (BALANCED if a.with_balanced else []):
        r = ls[ls.model == arm]
        if not len(r):
            print(f"  {arm}: no row in laststep_onestep_anova.csv")
            continue
        od = EP.mkdir(EP.T34 / "per_arm" / arm)
        r.to_csv(od / "laststep_onestep_anova.csv", index=False)
        n += 1
    print(f"wrote {n} per-model Task 3/4 tables under {EP.T34 / 'per_arm'}")
