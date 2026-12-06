#!/usr/bin/env python
"""Values of Figure S3A: one-step and rollout scores of Devo per held-out mouse stage and seed (step 1 of
methods/2_12_rollout_horizon_and_embedding.md).

Reads the per-stage score tables of the benchmark scorer (analyze_comprehensive.py; one row per model, target stage and cell
type) and writes one value per (method, metric, target stage, seed):
  one-step  perCT_delta = mean of delta_pearson          pearson = mean of pearson     (ev_mouse_<target>.csv)
  rollout   perCT_delta = mean of delta_pearson_gensrc   pearson = mean of pearson     (ev_mouseroll_<target>.csv)
The mean runs over the cell types with a value and with at least 30 generated cells (n_gen >= 30), the rule of the benchmark
figures (aggregation "canon"). A (target, seed) without such a cell type has no row; this is the case for the one-step
perCT_delta at E5.25.

Usage:   python compute_s3_values.py
Inputs:  eval_paths.T12/ev_mouse_<target>.csv, eval_paths.T12/ev_mouseroll_<target>.csv
Output:  eval_paths.SCORES/s3/s3_values_latent_horizon.csv (copy in source_data/embryo/s3_values_latent_horizon.csv)
"""
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import eval_paths as P  # noqa: E402

RS = str(P.T12)
HELD = ["E5.25", "E6.75", "E7.75", "E8.25", "E8.5a", "E13.5"]
SEEDS = ["s42", "s1", "s2"]
MIN_NGEN = 30
rows = []


def add(fam, panel, method, metric, agg, t, s, v):
    rows.append(dict(model_family=fam, panel=panel, method=method, metric=metric, agg=agg,
                     target=t, seed=s, value=float(v)))


def perct(d, col, fam, panel, method, metric, t, s):
    x = d[[col, "n_gen"]].dropna(subset=[col])
    y = x[x.n_gen >= MIN_NGEN]
    if len(y):
        add(fam, panel, method, metric, "canon", t, s, y[col].mean())


F = "latent"
for t in HELD:
    d1, d2 = pd.read_csv(f"{RS}/ev_mouse_{t}.csv"), pd.read_csv(f"{RS}/ev_mouseroll_{t}.csv")
    for s in SEEDS:
        m = f"v2u_hoct_symdrop_latae200r5_{s}"
        a, b = d1[d1.model == m], d2[d2.model == m + "_rollout"]
        assert len(a) and len(b), (t, s, len(a), len(b))
        perct(a, "delta_pearson", F, "horizon", "one-step", "perCT_delta", t, s)
        perct(a, "pearson", F, "horizon", "one-step", "pearson", t, s)
        perct(b, "delta_pearson_gensrc", F, "horizon", "rollout", "perCT_delta", t, s)
        perct(b, "pearson", F, "horizon", "rollout", "pearson", t, s)

df = pd.DataFrame(rows)
out = P.mkdir(P.S3) / "s3_values_latent_horizon.csv"
# six decimals, written without trailing zeros (the format of the stored table)
df["value"] = df["value"].map(lambda v: float("%.6f" % v))
df.to_csv(out, index=False)

print("wrote", out, len(df), "rows")
