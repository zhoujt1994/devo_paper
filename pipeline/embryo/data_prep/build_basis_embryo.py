#!/usr/bin/env python
"""Per-gene mean and standard deviation, and a principal basis, of the embryo TRAINING data (step 6 of methods/2_03_embryo_conditions_and_training_data.md).

The latent model (DEVO_LATENT=ae) standardises genes with `mean` and `sd` of this file before its encoder; the learned encoder and
decoder do not use the basis V (only the fixed PCA codec of the package does). Only frames with split == 'train' of the three
all-time-point zarrs are used, that is the frames that the deployed model trains on; E8.5b and every held-out stage are excluded.
The first 4,000 trajectories per species are read and at most 60,000 cells per species are kept (generator seed 0).

Input   $DEVO_PAPER_WORK/embryo/zarr/devo_{mouse,zebrafish,human}_ot_alltime_data.zarr   (step 2 of methods/2_02_embryo_ot_trajectories.md)
Output  $DEVO_PAPER_WORK/embryo/latent/basis_embryo_train.npz   (mean[G], sd[G], V[G,200], sv[200]; G = 1,925)
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "code"))
from common.paths import WORK

import zarr, numpy as np
from sklearn.decomposition import PCA
D = str(WORK / "embryo" / "zarr"); X = []
OUT = WORK / "embryo" / "latent" / "basis_embryo_train.npz"; OUT.parent.mkdir(parents=True, exist_ok=True)
for sp in ("mouse", "zebrafish", "human"):
    z = zarr.open(f"{D}/devo_{sp}_ot_alltime_data.zarr", mode="r"); keep = np.asarray(z["split"][0], dtype=str) == "train"
    v = np.asarray(z["video"][:4000]); v = v[:, keep].reshape(-1, v.shape[-1]); v = v[np.abs(v).sum(1) > 0]
    X.append(v[np.random.default_rng(0).choice(len(v), min(60000, len(v)), replace=False)]); print(sp, keep.sum(), "train frames", v.shape, flush=True)
X = np.vstack(X).astype(np.float64); mu, sd = X.mean(0), X.std(0) + 1e-3; p = PCA(200, random_state=0).fit((X - mu) / sd)
np.savez(OUT, mean=mu.astype(np.float32), sd=sd.astype(np.float32), V=p.components_.T.astype(np.float32), sv=np.sqrt(p.explained_variance_).astype(np.float32))
print("cells", X.shape, "var explained by 100 PCs", round(p.explained_variance_ratio_[:100].sum(), 3))
