#!/usr/bin/env python
"""STATE training data of one fold of the organoid five-fold benchmark (step 3 of methods/3_03_organoid_benchmark_comparison_methods.md; called by training/run_state_loo.sh).

Row schema of the STATE build of the embryo benchmark (obs perturbation / cell_type / batch, obsm X_hvg = the 1,925-gene space):
  organoid rows  the training studies of fold LOO_FOLD (every study of the other four folds plus the four train-only
                 studies), each study its own chain of culture days, read from the within-study OT builds (HVG coupling
                 space; the zarrs that the Devo model of the fold trains on; training frames only, unique cells, at
                 most ORGANOID_MAXC = 2,000 cells per day). Every ordered pair of days (i, j > i) of a study is emitted:
                 the source cells are `control`, the target cells carry the label `to_orgday_<day>`, whose feature is
                 the 1-dimensional developmental coordinate u of 'organoid culture day <day>' (target u only).
                 cell_type = <study>_<i> (the source frame), batch = human.
  No embryo rows (the models of the paper are trained from random initialization on organoid data only).

Inputs
  LOO_FOLD                 fold number 1 to 5
  LOO_OUT                  output folder
  within-study OT builds   $DEVO_PAPER_WORK/organoid_disease/ksweep/datasets_ksweep_hvg/devo_organoid_<study>_ot_alltime_data.zarr
                           (arrays video, real_cell_type, stage, split)
  STATE_SHIP_DATA          data folder of the embryo STATE build (state_expr_nc_tgt/data): pert_features.pt (feature
                           of `control`, and a check that a label never changes its value) and dev.h5ad (gene names)
  helper modules of the baselines group: baseline_cond (u_of_stage), baseline_data (load_organoid_organ_frames)
Outputs
  <LOO_OUT>/data/{dev.h5ad, pert_features.pt, config.toml}
"""
import os, sys
from pathlib import Path
import numpy as np, pandas as pd, anndata as ad, torch

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "code"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "modules"))
sys.path.insert(0, os.environ.get("BL_CODE_DIR", str(Path(__file__).resolve().parents[2] / "baselines" / "lib")))
from common.paths import WORK
os.environ["BASE_SHARED_U"] = "1"
import baseline_cond as _BC, baseline_data as _BD
from baseline_data import load_organoid_organ_frames
import organoid_common as _OC

OUT = os.environ["LOO_OUT"]; MAXC = int(os.environ.get("ORGANOID_MAXC", 2000))
SHIP = os.environ.get("STATE_SHIP_DATA", str(WORK / "baselines" / "state_data" / "state_expr_nc_tgt" / "data"))
FOLD = os.environ["LOO_FOLD"].strip()
_held = _OC.ORGANOID_FOLDS[int(FOLD)]; HELD = f"fold{FOLD}"
STUDIES = [x for v in _OC.ORGANOID_FOLDS.values() for x in v if x not in _held] + list(_OC.ORGANOID_FOLD_TRAIN_ONLY)
ZDIR = str(WORK / "organoid_disease" / "ksweep" / "datasets_ksweep_hvg")
feat = {str(k): [float(x) for x in np.atleast_1d(np.asarray(v, dtype=np.float32))] for k, v in torch.load(f"{SHIP}/pert_features.pt", weights_only=False).items()}
Xs, pert, ct, batch = [], [], [], []
for st in STUDIES:
    _BD.ORGANOID_ZARRS[st] = f"{ZDIR}/devo_organoid_{st}_ot_alltime_data.zarr"
    fr = load_organoid_organ_frames(st, None, split="train", unique_cells=True, max_unique=MAXC)
    for i in range(len(fr)):
        for j in range(i + 1, len(fr)):
            day = int(round(fr[j]["time"])); lab = f"to_orgday_{day}"; u = float(_BC.u_of_stage("human", fr[j]["stage"]))
            assert lab not in feat or abs(feat[lab][0] - u) < 1e-6, (lab, feat.get(lab), u); feat[lab] = [u]
            for X, pv in ((fr[i]["X"], "control"), (fr[j]["X"], lab)):
                Xs.append(X); n = len(X); pert += [pv] * n; ct += [f"{st}_{i}"] * n; batch += ["human"] * n
    print(f"  {st}: {len(fr)} days, {len(fr) * (len(fr) - 1) // 2} ordered pairs", flush=True)
n_org = sum(len(x) for x in Xs)
# every row must be log1p of counts scaled to 10,000 per cell
X = np.vstack(Xs).astype(np.float32); rs = np.expm1(X[::max(1, len(X) // 500)].astype(np.float64)).sum(1); assert np.allclose(rs, 1e4, rtol=1e-3), (rs.min(), rs.max())
obs = pd.DataFrame({"perturbation": pd.Categorical(pert), "cell_type": pd.Categorical(ct), "batch": pd.Categorical(batch)})
a = ad.AnnData(X=X, obs=obs); a.obsm["X_hvg"] = X.copy()
# plain object-dtype indexes: cell_load reads var/_index as an HDF5 dataset, and a pandas string-dtype index is written as a group
a.obs.index = pd.Index([str(i) for i in range(a.n_obs)]).astype(object); a.var.index = pd.Index([str(v) for v in ad.read_h5ad(f"{SHIP}/dev.h5ad", backed="r").var_names]).astype(object)
os.makedirs(f"{OUT}/data", exist_ok=True); a.write(f"{OUT}/data/dev.h5ad")
used = {k: feat[k] for k in sorted(set(pert))}; assert all(len(v) == 1 for v in used.values()); torch.save({str(k): torch.tensor([float(v[0])], dtype=torch.float32) for k, v in used.items()}, f"{OUT}/data/pert_features.pt")      # tensors: cell_load reads .shape
open(f"{OUT}/data/config.toml", "w").write(f'[datasets]\ndev = "{OUT}/data"\n\n[training]\ndev = "train"\n\n[fewshot]\n')
print(f"STATE_LOO_BUILD_DONE held={HELD} rows={len(a):,} organoid={n_org:,} ({100 * n_org / len(a):.1f}%) perts={obs.perturbation.nunique()} cts={obs.cell_type.nunique()} batches={obs.batch.value_counts().to_dict()}", flush=True)
