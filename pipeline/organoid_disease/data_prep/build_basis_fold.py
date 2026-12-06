#!/usr/bin/env python
"""Step 1 of methods/3_02_organoid_benchmark_devo.md: initial latent basis of the Devo model of one fold.

Cells come from the within-study OT builds (step 3 of methods/3_01_organoid_atlases_and_trajectories.md) of the TRAINING studies of the fold (the held-out fold is never read): per
study and day up to 600 random trajectory rows, deduplicated by the source cell (src_row), numpy generator with seed 0. The
output holds the mean and sd per gene and a 200-component PCA (random_state 0) of the z-scored cells. The training (step 2 of methods/3_02_organoid_benchmark_devo.md)
initialises the first linear layers of the encoder and decoder with the first DEVO_LATENT_K components.

Usage   python build_basis_fold.py <k>          (k = 1..5; CPU, 5 GB, less than 1 min)
Input   WORK/organoid_disease/ksweep/datasets_ksweep_hvg/devo_organoid_<study>_ot_alltime_data.zarr
Output  WORK/organoid_disease/fold/bases/basis_fold<k>.npz   (mean, sd, V[genes, 200], sv, studies)
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "code"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "modules"))
from common.paths import WORK

import numpy as np, zarr
from sklearn.decomposition import PCA
import organoid_common as OC

D = OC.KSWEEP_DIR
OUT = WORK / "organoid_disease" / "fold" / "bases"
k = int(sys.argv[1]); held = OC.ORGANOID_FOLDS[k]
ST = [s for f in OC.ORGANOID_FOLDS.values() for s in f if s not in held] + list(OC.ORGANOID_FOLD_TRAIN_ONLY)
rng = np.random.default_rng(0); X, S = [], []
for s in ST:
    z = zarr.open(f"{D}/devo_organoid_{s}_ot_alltime_data.zarr", mode="r"); V, R = z["video"], z["src_row"][:]
    n, T = R.shape
    for t in range(T):
        u, first = np.unique(R[:, t], return_index=True); pick = np.sort(rng.choice(first, min(600, len(first)), replace=False))
        X.append(V.get_orthogonal_selection((pick, t, slice(None))).astype(np.float32)); S += [s] * len(pick)
    print(s, n, T, flush=True)
X = np.vstack(X).astype(np.float64); mu, sd = X.mean(0), X.std(0) + 1e-3
p = PCA(200, random_state=0).fit((X - mu) / sd)
OUT.mkdir(parents=True, exist_ok=True)
np.savez(OUT / f"basis_fold{k}.npz", mean=mu.astype(np.float32), sd=sd.astype(np.float32), V=p.components_.T.astype(np.float32),
         sv=np.sqrt(p.explained_variance_).astype(np.float32), studies=np.array(ST))
assert not set(held) & set(S), "held-out study read"
print(f"BASIS_FOLD_DONE {k}: {X.shape[0]} cells from {len(ST)} studies; held out {held}")
