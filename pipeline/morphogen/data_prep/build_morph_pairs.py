#!/usr/bin/env python
"""Step 1 of methods/4a_02_morphogen_heldout_combinations.md: training zarr of the deployed split with random or with OT pairing.

The rows are those of lib/build_morphogen_zarr_v3.py (same plates, same split, same processed matrix, 800 pairs per
(cocktail, plate) group, seed 0, same python `random` stream that draws a control c and a treated cell t per row).
The only difference between the two zarrs is the control cell of each row:
  PAIRING=random : c as drawn by the stream (this zarr equals the deployed training zarr of step 6 of methods/4a_01_morphogen_panels_design_and_split.md; data_prep/verify_zarrs.py checks it);
  PAIRING=ot     : the stream is replayed, every row keeps its treated cell t, and c is replaced by a draw from the
                   column of t in the entropic coupling of its (plate, cocktail) group (data_prep/ot_couple.py).
The zarr is written by `write_zarr` of lib/build_morphogen_zarr_v3.py: rows in stream order, one row per chunk.
This is the version that produced the models of the paper.

MODE=prep  : replay the stream; save the rows (group, c, t) and, per plate, the PCA(50) coordinates of a control
             subsample (at most 2,000 cells) and of every treated training cell.
MODE=write : write the zarr of PAIRING.

Inputs:  <work>/morphogen/datasets/morphogen_adata_panel1980_processed.h5ad (step 6 of methods/4a_01_morphogen_panels_design_and_split.md), the metadata table;
         for PAIRING=ot also <work>/morphogen/ot_pairing/morph/data/ot_choice.npz (data_prep/ot_couple.py).
Outputs: <work>/morphogen/ot_pairing/morph/data/prep.npz; morph_train_<PAIRING>.zarr; rows_<PAIRING>.npz.
Environment: MODE=prep|write, PAIRING=random|ot.
"""
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1] / "lib"))
import mpaths as MP  # noqa: E402  (locations; also puts <repo>/code on sys.path)
import os
import sys
import time
import random

import numpy as np
import pandas as pd

F4 = MP.F4
sys.path.insert(0, MP.LIB)
sys.dont_write_bytecode = True
import build_morphogen_zarr_v3 as O                        # noqa: E402  (original module; main() not run)
import panel_a_design_matrix as A                          # noqa: E402

HERE = MP.OTM
MODE = os.environ["MODE"]
PAIRING = os.environ.get("PAIRING", "random")
N_CTRL = 2000
N_PC = 50
PCA_FIT_MAX = 60000   # cells used to FIT the per-plate PCA (all controls + treated subsample)


def setup():
    """O.main() up to the groups, verbatim logic."""
    random.seed(O.SEED)
    np.random.seed(O.SEED)
    meta = pd.read_csv(O.META, index_col=0, usecols=lambda c: c in (
        "", "Unnamed: 0", "morphogen", "sample", "final_clustering"))
    plate = meta["sample"].map(O.SAMPLE)
    obs = pd.DataFrame(index=meta.index)
    obs["morphogen"] = meta["morphogen"].astype(str)
    obs["plate"] = plate.values
    obs["stage"] = "organoid culture day 10"
    obs["disease"] = "healthy"
    obs["drug"] = "none"
    obs["growth_factor"] = obs["morphogen"]
    obs["species"] = "human"
    obs["neigh_graph"] = "none"
    obs["real_cell_type"] = obs["plate"]
    cocktails = sorted(obs["morphogen"].unique())
    assert len(cocktails) == 206
    doses = pd.DataFrame([A.parse(c) for c in cocktails], index=cocktails)
    on_kept = sorted(set(obs.loc[obs["plate"].isin(O.KEEP), "morphogen"]))
    train, singles, shh_fgf8 = A.train_v3(on_kept, doses.loc[on_kept])
    train = set(train)
    keep_rows = obs["plate"].isin(O.KEEP).to_numpy()
    obs_k = obs[keep_rows].reset_index(drop=True)
    gtr = O.groups_within_plate(obs_k, sorted(train), O.KEEP)
    print(f"TRAIN: {len(gtr)} groups -> {O.TRAIN_BATCH * len(gtr)} pairs; "
          f"{len(train)} train cocktails", flush=True)
    return meta, obs_k, keep_rows, gtr


def replay(gtr, batch):
    """O.build_pairs(no_replace=False) random stream, without materialising rows."""
    g, cr, tt = [], [], []
    for gi, (_, ci, ti) in enumerate(gtr):
        for _ in range(batch):
            c = random.choice(ci)
            t = random.choice(ti)
            g.append(gi); cr.append(c); tt.append(t)
    return np.array(g), np.array(cr), np.array(tt)


def load_X(meta, keep_rows):
    X, panel, idx = O.load_matrix()
    assert (idx == meta.index.values.astype(str)).all()
    return X[keep_rows].tocsr()


def prep():
    from sklearn.decomposition import PCA
    meta, obs_k, keep_rows, gtr = setup()
    g, cr, tt = replay(gtr, O.TRAIN_BATCH)
    Xk = load_X(meta, keep_rows)
    plates = sorted({p for (_, p), _, _ in gtr})
    out = dict(row_group=g, row_c_rand=cr, row_t=tt,
               group_cocktail=np.array([c for (c, _), _, _ in gtr]),
               group_plate=np.array([p for (_, p), _, _ in gtr]))
    for p in plates:
        ci = next(c for (_, pp), c, _ in gtr if pp == p)       # plate's control rows (same for all groups)
        rng = np.random.default_rng([20261116, plates.index(p)])
        csub = np.sort(rng.choice(ci, size=min(N_CTRL, len(ci)), replace=False))
        tall = np.unique(np.concatenate([t for (_, pp), _, t in gtr if pp == p]))
        nfit_t = min(len(tall), PCA_FIT_MAX - len(ci)) if len(ci) < PCA_FIT_MAX else 0
        fit_rows = np.concatenate([ci, rng.choice(tall, size=nfit_t, replace=False)])
        pca = PCA(n_components=N_PC, svd_solver="randomized", random_state=0)
        pca.fit(Xk[fit_rows].toarray())
        out[f"{p}_ctrl_rows"] = csub
        out[f"{p}_ctrl_pc"] = pca.transform(Xk[csub].toarray()).astype(np.float32)
        out[f"{p}_treat_rows"] = tall
        out[f"{p}_treat_pc"] = pca.transform(Xk[tall].toarray()).astype(np.float32)
        out[f"{p}_evr"] = pca.explained_variance_ratio_
        print(f"plate {p}: {len(ci)} controls (subsample {len(csub)}), {len(tall)} treated train "
              f"cells; PCA fit on {len(fit_rows)} cells, EVR50 {pca.explained_variance_ratio_.sum():.3f}",
              flush=True)
    np.savez(f"{HERE}/data/prep.npz", **out)
    print(f"wrote {HERE}/data/prep.npz: {len(g)} rows", flush=True)


def write():
    meta, obs_k, keep_rows, gtr = setup()
    g, cr, tt = replay(gtr, O.TRAIN_BATCH)
    P = np.load(f"{HERE}/data/prep.npz")
    assert np.array_equal(g, P["row_group"]) and np.array_equal(cr, P["row_c_rand"]) \
        and np.array_equal(tt, P["row_t"]), "stream replay differs from prep"
    if PAIRING == "random":
        cc = cr
    else:
        Q = np.load(f"{HERE}/data/ot_choice.npz")
        assert np.array_equal(Q["row_t"], tt)
        cc = Q["row_c_ot"]
        # every OT source is a same-plate control
        pl = obs_k["plate"].to_numpy(); gf = obs_k["growth_factor"].to_numpy()
        assert (pl[cc] == pl[tt]).all() and (gf[cc] == O.CONTROL).all()
    Xk = load_X(meta, keep_rows)
    n = len(tt)
    vid = np.zeros((n, 2, Xk.shape[1]), dtype=np.float32)
    vid[:, 0] = Xk[cc].toarray()
    vid[:, 1] = Xk[tt].toarray()
    m = {k: np.empty((n, 2), dtype="U500") for k in O.FIELDS}
    for k in O.FIELDS:
        col = obs_k[k].to_numpy().astype(str)
        m[k][:, 0] = col[cc]
        m[k][:, 1] = col[tt]
    path = f"{HERE}/data/morph_train_{PAIRING}.zarr"
    O.write_zarr(path, vid, m)
    np.savez(f"{HERE}/data/rows_{PAIRING}.npz", c=cc, t=tt, g=g)
    d = np.sqrt(((vid[:, 0] - vid[:, 1]) ** 2).sum(1))
    print(f"PAIRING={PAIRING}: mean source-target Euclid (1980 lognorm) {d.mean():.3f} "
          f"median {np.median(d):.3f}", flush=True)
    print("WRITE_DONE", path, flush=True)


if __name__ == "__main__":
    {"prep": prep, "write": write}[MODE]()
