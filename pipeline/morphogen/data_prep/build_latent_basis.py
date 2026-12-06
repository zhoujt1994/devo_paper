#!/usr/bin/env python
"""Step 2 of methods/4a_02_morphogen_heldout_combinations.md: latent basis of the latent-space Devo runs on the deployed split (runs
lat_random_s* and lat_ot_s*).

Mean, sd (+1e-3) and a 200-component PCA (random_state 0) of the z-scored training cells; keys mean, sd, V, sv.
Cells: both frames of the two training zarrs of step 8, each cell once (the treated cells are the same in both;
controls are the union of the random and of the OT sources). Expression is the model input (1,980-gene panel,
10,000 counts over the first 1,925 channels, log1p).

Inputs:  <work>/morphogen/ot_pairing/morph/data/rows_random.npz, rows_ot.npz, morph_train_{random,ot}.zarr (step 1 of methods/4a_02_morphogen_heldout_combinations.md).
Outputs: <work>/morphogen/ot_pairing/morph/latent/basis_morph_deployed_train.npz.
"""
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1] / "lib"))
import mpaths as MP  # noqa: E402  (locations; also puts <repo>/code on sys.path)
import os, sys
sys.dont_write_bytecode = True
os.environ.setdefault("MODE", "prep")
import numpy as np
from sklearn.decomposition import PCA
sys.path.insert(0, MP.PIPE + '/data_prep')
import build_morph_pairs as BP
H = BP.HERE
R, O = np.load(f"{H}/data/rows_random.npz"), np.load(f"{H}/data/rows_ot.npz")
assert np.array_equal(R["t"], O["t"])
cells = np.unique(np.concatenate([R["c"], O["c"], R["t"]]))
meta, obs_k, keep_rows, gtr = BP.setup()
Xk = BP.load_X(meta, keep_rows)
X = Xk[cells].toarray().astype(np.float64)
# check against the zarr: a few rows of both zarrs equal the matrix rows used here
import zarr
for name, rr in (("random", R), ("ot", O)):
    z = zarr.open(f"{H}/data/morph_train_{name}.zarr", mode="r")
    for i in (0, 12345, 99199):
        assert np.array_equal(np.asarray(z["video"][i, 0]), Xk[rr["c"][i]].toarray().ravel()), (name, i)
        assert np.array_equal(np.asarray(z["video"][i, 1]), Xk[rr["t"][i]].toarray().ravel()), (name, i)
mu, sd = X.mean(0), X.std(0) + 1e-3
p = PCA(200, random_state=0).fit((X - mu) / sd)
out = f"{H}/latent/basis_morph_deployed_train.npz"
np.savez(out, mean=mu.astype(np.float32), sd=sd.astype(np.float32), V=p.components_.T.astype(np.float32),
         sv=np.sqrt(p.explained_variance_).astype(np.float32), cell_rows=cells)
nc = len(np.unique(np.concatenate([R["c"], O["c"]])))
print(f"BASIS_DONE {out}: {X.shape[0]} cells ({len(np.unique(R['t']))} treated + {nc} control), G={X.shape[1]}, "
      f"EVR200={p.explained_variance_ratio_.sum():.3f}")
