#!/usr/bin/env python
"""Step 2 of methods/4a_06_morphogen_heldout_dose.md (first part): train and test zarr of one unseen-dose case.

Split: CASE=<FACTOR>:<level> (SHH:150, RA:100 or SHH:500). Test = every cocktail of the kept plates whose dose of
FACTOR equals <level> (single-factor cocktails and combinations); training = every other cocktail of the kept
plates. The script asserts that the level is absent from training.
Processing, plates, within-plate pairing, 800 pairs per group with replacement for training, at most 400 distinct
cells per group for test, seed 0 and the zarr writer (rows in build order, one row per chunk) are those of
lib/build_morphogen_zarr_v3.py; the functions are copied from it. This is the version that produced the models of
the paper.
In addition the row indices (control row, treated row, group) of every pair are saved, so that the OT arm keeps the
treated cell of each row and the latent basis is built from the training cells.

Inputs:  <work>/morphogen/datasets/morphogen_adata_panel1980_processed.h5ad (step 6 of methods/4a_01_morphogen_panels_design_and_split.md), the metadata table.
Outputs: <work>/morphogen/morph_dose/data/<tag>/train_random.zarr, test.zarr, rows_random.npz, rows_test.npz and group tables
         (tag = factor in lower case + level, for example shh150).
Environment: CASE.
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
import h5py
import scipy.sparse as sp
import zarr
from zarr.storage import LocalStore

sys.path.insert(0, MP.LIB)
sys.dont_write_bytecode = True
import panel_a_design_matrix as A                              # noqa: E402

DATA = MP.DS
RAW = MP.RAW_H5AD                     # raw counts
CHUNK = 20000
META = MP.META
PANEL = os.environ.get("PANEL", f"{DATA}/morphogen_panel1980.npy")
MD = MP.DOSE
CASE_F, CASE_L = os.environ["CASE"].split(":")
CASE_L = float(CASE_L)
TAG = f"{CASE_F.lower()}{CASE_L:g}"
OUT_DIR = f"{MD}/data/{TAG}"
OUT_TRAIN = f"{OUT_DIR}/train_random.zarr"
OUT_TEST = f"{OUT_DIR}/test.zarr"

CONTROL = A.CONTROL
SEED = 0
# 800, not the old build's 40. The pairing key changed from (cocktail x final_clustering)
# to (cocktail x plate), which collapsed the group count from about 2,758 to 124. At 40
# draws per group that gave 4,960 training pairs against the old zarr's 110,320, a 22-fold
# cut, and it left 286,781 available treated cells almost untouched: the median group holds
# 1,045 cells and was being sampled 40 times. 800 restores the old scale (124 x 800 =
# 99,200 rows) while keeping every group equally weighted, which is the right choice because
# the cocktail is the unit of replication, not the cell.
TRAIN_BATCH = int(os.environ.get("TRAIN_BATCH", "800"))
# 400 distinct cells per held-out group. The old test build took 2, which left each cocktail
# measured from about 20 cells while the median group holds 1,074.
# An earlier measurement showed what that costs: the ground truth's own retest reliability caps the
# correlation any model can reach, so the test set was the limiting factor, not the model.
TEST_BATCH = int(os.environ.get("TEST_BATCH", "400"))
KEEP = [p.strip() for p in os.environ.get("PLATES", "p1,p3,p4,p5").split(",") if p.strip()]
DRY = os.environ.get("DRY", "0") == "1"
STAGE = os.environ.get("STAGE", "all")
assert STAGE in ("all", "train", "test"), f"STAGE must be all|train|test, got {STAGE}"

SAMPLE = {"iGlut_post_p1": "p1", "iGlut_post_p2": "p2", "iGlut_pre": "p3",
          "iGABA_post": "p4", "iGABA_pre": "p5"}
BACKGROUND = {"p1": "NGN2", "p2": "NGN2", "p3": "NGN2", "p4": "ASCL1", "p5": "ASCL1"}
FIELDS = ["stage", "species", "drug", "disease", "growth_factor",
          "real_cell_type", "neigh_graph"]


def load_matrix():
    """Raw counts -> 1980-panel subset -> CP10K on the FIRST 1925 channels -> log1p.

    The 1980-gene panel is NOT a subset of the 2000-gene one: only 697 of its genes appear
    there. So the processed 2000-panel h5ad cannot be reused, and the matrix is
    rebuilt from raw counts in the order the legacy pipeline used, which is subset first,
    then CP10K over the subset, then log1p (build_morphogen_zarr_panel2000.py docstring).
    All 1980 genes are present in the raw file, so no channel is empty.

    The result is cached, because the subset pass reads a 62,710-gene sparse matrix.
    """
    panel = np.load(PANEL, allow_pickle=True).astype(str)
    cache = f"{DATA}/morphogen_adata_panel{len(panel)}_processed.h5ad"
    if os.path.exists(cache):
        import anndata as ad
        a = ad.read_h5ad(cache)
        assert (a.var_names.values.astype(str) == panel).all(), \
            f"{cache} holds a different panel; delete it and rerun"
        print(f"reusing {cache}", flush=True)
        return a.X.tocsr(), panel, a.obs_names.values.astype(str)

    with h5py.File(RAW, "r") as f:
        genes = f["var/_index"][:].astype(str)
        obs_index = f["obs/_index"][:].astype(str)
        n_cells = len(obs_index)
        pos = {g: i for i, g in enumerate(genes)}
        missing = [g for g in panel if g not in pos]
        assert not missing, f"panel genes absent from the raw h5ad: {missing[:10]}"
        cols = np.array([pos[g] for g in panel])
        remap = np.full(len(genes), -1, dtype=np.int64)
        remap[cols] = np.arange(len(panel))

        X = f["X"]
        indptr = X["indptr"][:]
        data_ds, ind_ds = X["data"], X["indices"]
        blocks = []
        for start in range(0, n_cells, CHUNK):
            stop = min(start + CHUNK, n_cells)
            lo, hi = indptr[start], indptr[stop]
            dat, ind = data_ds[lo:hi], ind_ds[lo:hi]
            ptr = (indptr[start:stop + 1] - lo).astype(np.int64)
            newcol = remap[ind]
            keep = newcol >= 0
            rows = np.repeat(np.arange(stop - start), np.diff(ptr))
            newptr = np.concatenate([[0], np.cumsum(
                np.bincount(rows[keep], minlength=stop - start))]).astype(np.int64)
            blocks.append(sp.csr_matrix((dat[keep].astype(np.float32), newcol[keep],
                                         newptr), shape=(stop - start, len(panel))))
            if (start // CHUNK) % 10 == 0:
                print(f"  subset {stop}/{n_cells}", flush=True)
    Xp = sp.vstack(blocks, format="csr")
    del blocks
    # CP10K DENOMINATOR: the FIRST 1925 CHANNELS ONLY, not all 1980. The base checkpoint was trained on a 1925-gene panel
    # normalised by the sum over those 1925 genes. If the 55 appended genes entered the
    # denominator, every inherited channel would shift by a cocktail-dependent factor, and
    # the checkpoint surgery in M3 would hand the old weights an input distribution they
    # never saw. build_panel1980.py writes the base panel first, in its original order, so
    # the first 1925 columns are exactly that panel.
    n_base = int(os.environ.get("N_BASE", "1925"))
    assert len(panel) >= n_base, f"panel has {len(panel)} genes, fewer than {n_base}"
    tot = np.asarray(Xp[:, :n_base].sum(1)).ravel()
    tot[tot == 0] = 1.0
    Xp = (sp.diags((1e4 / tot).astype(np.float32)) @ Xp).tocsr()
    Xp.data = np.log1p(Xp.data).astype(np.float32)

    import anndata as ad
    ad.AnnData(X=Xp, obs=pd.DataFrame(index=obs_index),
               var=pd.DataFrame(index=panel)).write(cache)
    print(f"wrote {cache}", flush=True)
    return Xp, panel, obs_index


def groups_within_plate(obs, cocktails, plates):
    """[(label, control row ids, treated row ids)] with both sides on one plate."""
    out = []
    gf = obs["growth_factor"].to_numpy()
    pl = obs["plate"].to_numpy()
    for p in plates:
        ci = np.where((gf == CONTROL) & (pl == p))[0]
        if not len(ci):
            print(f"  plate {p} has no CONTROL cells, so it contributes nothing", flush=True)
            continue
        for c in cocktails:
            if c == CONTROL:
                continue
            ti = np.where((gf == c) & (pl == p))[0]
            if len(ti):
                out.append(((c, p), ci, ti))
    return out


def build_pairs(X, obs, groups, batch, no_replace):
    n = (sum(min(batch, len(t)) for _, _, t in groups) if no_replace
         else batch * len(groups))
    F, C = 2, X.shape[1]
    vid = np.zeros((n, F, C), dtype=np.float32)
    meta = {k: np.empty((n, F), dtype="U500") for k in FIELDS}
    rc, rt, rg = (np.full(n, -1, dtype=np.int64) for _ in range(3))
    i = 0
    for gi, (_, ci, ti) in enumerate(groups):
        if no_replace:
            picks = list(np.random.default_rng(SEED + i).permutation(ti)[:min(batch, len(ti))])
        else:
            picks = [None] * batch
        for t_pick in picks:
            c = random.choice(ci)
            t = random.choice(ti) if t_pick is None else t_pick
            rc[i], rt[i], rg[i] = c, t, gi
            vid[i, 0] = X[c].toarray().ravel()
            vid[i, 1] = X[t].toarray().ravel()
            mc, mt = obs.iloc[c], obs.iloc[t]
            for k in FIELDS:
                meta[k][i, 0] = mc[k]
                meta[k][i, 1] = mt[k]
            i += 1
    assert i == n, (i, n)
    return vid, meta, (rc, rt, rg)


def write_zarr(path, vid, meta):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    store = LocalStore(path)
    root = zarr.group(store=store, overwrite=True)
    comp = zarr.codecs.BloscCodec(cname="zstd", clevel=5,
                                  shuffle=zarr.codecs.BloscShuffle.shuffle)
    F = vid.shape[1]
    t0 = time.time()
    root.create_array("video", data=vid, chunks=(1, F, vid.shape[2]), compressor=comp)
    print(f"  video {vid.shape} in {time.time() - t0:.1f}s", flush=True)
    for name, arr in meta.items():
        root.create_array(name, data=np.char.encode(np.asarray(arr).astype(str), "utf-8"),
                          chunks=(1, F))
    zarr.consolidate_metadata(store)
    print(f"  wrote {path}", flush=True)


def main():
    random.seed(SEED)
    np.random.seed(SEED)

    meta = pd.read_csv(META, index_col=0, usecols=lambda c: c in (
        "", "Unnamed: 0", "morphogen", "sample", "final_clustering"))
    assert set(meta["sample"].unique()) == set(SAMPLE), \
        f"the sample column changed: {sorted(meta['sample'].unique())}"
    plate = meta["sample"].map(SAMPLE)

    obs = pd.DataFrame(index=meta.index)
    obs["morphogen"] = meta["morphogen"].astype(str)
    obs["plate"] = plate.values
    obs["stage"] = "organoid culture day 10"
    obs["disease"] = "healthy"
    obs["drug"] = "none"
    obs["growth_factor"] = obs["morphogen"]
    obs["species"] = "human"
    obs["neigh_graph"] = "none"
    # the plate, NOT final_clustering. See CHANGE 3 in the docstring: this is a scoring
    # label, not a conditioning field, and final_clustering is a post-treatment variable.
    obs["real_cell_type"] = obs["plate"]

    cocktails = sorted(obs["morphogen"].unique())
    assert len(cocktails) == 206, f"expected 206 cocktails, found {len(cocktails)}"
    doses = pd.DataFrame([A.parse(c) for c in cocktails], index=cocktails)

    on_kept = sorted(set(obs.loc[obs["plate"].isin(KEEP), "morphogen"]))
    dropped = sorted(set(cocktails) - set(on_kept))
    print(f"plates kept: {', '.join(KEEP)}  "
          f"({', '.join(sorted({BACKGROUND[p] for p in KEEP}))})")
    print(f"cocktails on a kept plate: {len(on_kept)} of {len(cocktails)}; "
          f"{len(dropped)} exist only on a dropped plate")

    # LEAVE-ONE-DOSE-OUT SPLIT (replaces A.train_v3)
    assert CASE_F in A.FACTORS, CASE_F
    lv = sorted(doses.loc[on_kept, CASE_F].unique())
    assert CASE_L in lv and CASE_L > 0, f"{CASE_F} level {CASE_L} not among {lv}"
    held = sorted(c for c in on_kept if doses.loc[c, CASE_F] == CASE_L)
    train = set(on_kept) - set(held)
    nz = (doses.loc[on_kept, A.FACTORS] > 0).sum(1)
    assert held and CONTROL in train and not (train & set(held))
    assert all(doses.loc[c, CASE_F] != CASE_L for c in train), "held-out level in train"
    print(f"case {CASE_F}={CASE_L:g} ({TAG}): levels {lv}; {len(train)} train cocktails, {len(held)} held out "
          f"({int((nz.loc[held] == 1).sum())} single, {int((nz.loc[held] > 1).sum())} multi); "
          f"train singles {int((nz.loc[sorted(train)] == 1).sum())}", flush=True)
    os.makedirs(OUT_DIR, exist_ok=True)
    pd.Series(sorted(train)).to_csv(f"{OUT_DIR}/train_cocktails.txt", index=False, header=False)
    pd.Series(held).to_csv(f"{OUT_DIR}/test_cocktails.txt", index=False, header=False)

    keep_rows = obs["plate"].isin(KEEP).to_numpy()
    obs_k = obs[keep_rows].reset_index(drop=True)
    print(f"cells kept: {int(keep_rows.sum())} of {len(obs)} "
          f"({100 * keep_rows.mean():.1f}%)")

    gtr = groups_within_plate(obs_k, sorted(train), KEEP)
    gte = groups_within_plate(obs_k, held, KEEP)
    n_tr = TRAIN_BATCH * len(gtr)
    n_te = sum(min(TEST_BATCH, len(t)) for _, _, t in gte)
    print(f"TRAIN: {len(gtr)} (cocktail x plate) groups -> {n_tr} pairs")
    print(f"TEST:  {len(gte)} (cocktail x plate) groups -> {n_te} pairs "
          f"(distinct cells, no replacement)")
    per_bg = pd.Series([BACKGROUND[p] for (_, p), _, _ in gte]).value_counts()
    print(f"  test groups per background: {per_bg.to_dict()}")
    both = {c for (c, p), _, _ in gte if BACKGROUND[p] == "NGN2"} & \
           {c for (c, p), _, _ in gte if BACKGROUND[p] == "ASCL1"}
    print(f"  held-out cocktails measured in BOTH backgrounds: {len(both)} "
          f"(this is the sample size for supplementary S2)")
    if DRY:
        print("DRY=1, so nothing was written")
        return

    X, panel, idx = load_matrix()
    assert (idx == meta.index.values.astype(str)).all(), \
        "the metadata table and the h5ad are not row aligned"
    print(f"X {X.shape} nnz={X.nnz} on panel {os.path.basename(PANEL)}", flush=True)
    Xk = X[keep_rows].tocsr()

    def save_rows(name, groups, r):
        ti_cat = np.concatenate([t for _, _, t in groups])
        ti_off = np.cumsum([0] + [len(t) for _, _, t in groups])
        np.savez(f"{OUT_DIR}/{name}.npz", c=r[0], t=r[1], g=r[2],
                 group_cocktail=np.array([c for (c, _), _, _ in groups]),
                 group_plate=np.array([p for (_, p), _, _ in groups]), ti_cat=ti_cat, ti_off=ti_off)

    assert STAGE == "all", "train and test share one random stream here; build both together"
    vid, m, r = build_pairs(Xk, obs_k, gtr, TRAIN_BATCH, no_replace=False)
    write_zarr(OUT_TRAIN, vid, m)
    save_rows("rows_random", gtr, r)
    del vid, m
    if True:
        vid, m, r = build_pairs(Xk, obs_k, gte, TEST_BATCH, no_replace=True)
        write_zarr(OUT_TEST, vid, m)
        save_rows("rows_test", gte, r)
        per = pd.Series(m["growth_factor"][:, 1]).value_counts()
        print(f"cells per held-out cocktail: n={per.size} median {int(per.median())} "
              f"min {int(per.min())} max {int(per.max())}")


if __name__ == "__main__":
    main()
