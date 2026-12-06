#!/usr/bin/env python
"""Reduce the rollout transition tables of the mouse to the models of Figure 2G and Figure S5 (step 4 of
methods/2_15_celltype_transitions.md).

From the tables of steps 2 and 3 of methods/2_15_celltype_transitions.md this keeps the three seeds of Devo, of STATE and of CellFlow and the rollout copy floor:
  ct_matrices_rollout_mouse.npz            -> keys "<pair>|OT", "<pair>|labels_src", "<pair>|labels_tgt" and "<pair>|<model>";
                                              the centroid arrays are dropped, the label arrays are stored as plain strings
  ct_alignment_rollout_mouse.csv           -> rows of the kept models, column pred_fp (file fingerprint) dropped
  ct_alignment_offdiag_rollout_mouse.csv   -> rows of the kept models
No value is changed.

Usage:   python reduce_fig2g_tables.py [output_folder]        (default eval_paths.T56/fig2g)
Inputs:  eval_paths.T56/ct_matrices_rollout_mouse.npz, ct_alignment_rollout_mouse.csv, ct_alignment_offdiag_rollout_mouse.csv
Outputs: ct_matrices_rollout_mouse_fig2g.npz, ct_alignment_rollout_mouse_fig2g.csv, ct_alignment_offdiag_rollout_mouse_fig2g.csv
         (copies in source_data/embryo/)
"""
import sys
from pathlib import Path

import numpy as np, pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import eval_paths as P  # noqa: E402

MODELS = ([f"hoct_symdrop_latae200r5_s{s}" for s in (42, 1, 2)]
          + ["state_expr_nc_tgt_bal", "state_expr_nc_tgt_bal_s1", "state_expr_nc_tgt_bal_s2"]
          + [f"cf_gene_alnu_s{s}_it180000" for s in (0, 1, 2)] + ["copy_rollout"])
KEEP = set(MODELS) | {"OT", "labels_src", "labels_tgt"}

out = P.mkdir(sys.argv[1] if len(sys.argv) > 1 else P.T56 / "fig2g")
z = np.load(P.T56 / "ct_matrices_rollout_mouse.npz", allow_pickle=True)
red = {}
for k in z.files:
    lab = k.split("|", 1)[1]
    if lab in KEEP:
        red[k] = z[k].astype(str) if lab.startswith("labels_") else z[k]
np.savez_compressed(out / "ct_matrices_rollout_mouse_fig2g.npz", **red)
for name in ("ct_alignment_rollout_mouse", "ct_alignment_offdiag_rollout_mouse"):
    d = pd.read_csv(P.T56 / f"{name}.csv")
    d = d[d.model.isin(MODELS)].drop(columns=["pred_fp"], errors="ignore")
    d.to_csv(out / f"{name}_fig2g.csv", index=False)
    print(f"{name}_fig2g.csv: {len(d)} rows, {d.model.nunique()} models")
print(f"ct_matrices_rollout_mouse_fig2g.npz: {len(red)} arrays -> {out}")
