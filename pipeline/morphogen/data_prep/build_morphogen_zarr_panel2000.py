"""Step 1 of methods/4a_01_morphogen_panels_design_and_split.md: processed expression matrix on the 2,000-gene panel.

The script subsets the raw counts to the 2,000-gene panel, normalizes every cell to 10,000 counts over the panel,
applies log1p, and writes the matrix (711,338 cells x 2,000 genes). It then also builds a train and a test zarr on
this panel with another split (MORPH_SPLIT v1, v2 or common); the paper does not use these zarrs. Only the
processed matrix is used, by step 2 of methods/4a_01_morphogen_panels_design_and_split.md. The processed matrix does not depend on MORPH_SPLIT, and it is reused when
it is present.

Inputs:  <data>/morphogen/induced_neurons_morph.h5ad, <data>/morphogen/morphogen_adata_meta.csv,
         <work>/morphogen/datasets/morphogen_panel2000.npy (step 1 of methods/4a_01_morphogen_panels_design_and_split.md).
Outputs: <work>/morphogen/datasets/morphogen_adata_panel2000_processed.h5ad;
         <work>/morphogen/datasets/devo_pretraining_sets/morphogen_train_sets2_panel2000*.zarr and
         <work>/morphogen/datasets/devo_testsets/morphogen_test_sets2_panel2000*.zarr (not used by the paper).
Environment: STAGE=all|train|test, MORPH_SPLIT=v1|v2|common.
"""
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1] / "lib"))
import mpaths as MP  # noqa: E402  (locations; also puts <repo>/code on sys.path)
import re
import os
import time
import random
import numpy as np
import pandas as pd
import h5py
import scipy.sparse as sp
import anndata as ad
import zarr
from zarr.storage import LocalStore

DATA = MP.DS
RAW = MP.RAW_H5AD
META = MP.META
PANEL = f"{DATA}/morphogen_panel2000.npy"
OUT_H5AD = f"{DATA}/morphogen_adata_panel2000_processed.h5ad"
SPLIT = os.environ.get("MORPH_SPLIT", "v1").strip() or "v1"
assert SPLIT in ("v1", "v2", "common"), f"MORPH_SPLIT must be v1|v2|common, got {SPLIT}"
_SUF = {"v1": "", "v2": "_v2", "common": "_common"}[SPLIT]
OUT_TRAIN = f"{DATA}/devo_pretraining_sets/morphogen_train_sets2_panel2000{_SUF}.zarr"
OUT_TEST = f"{DATA}/devo_testsets/morphogen_test_sets2_panel2000{_SUF}.zarr"

CHUNK = 20000
SEED = 0
TRAIN_BATCH = 40   # pairs per (cocktail x cell type) group, notebook cell 14
TEST_BATCH = 2     # notebook cell 17
CONTROL = "BMP4_0ng/ml+CHIR_0.0uM+FGF8_0uM+PM_0uM+RA_0uM+SHH_0uM+XAV_0.0uM"

# notebook cell 7 -- the cocktails that are TRAIN; everything else is TEST
TRAIN_COCKTAILS = [
    'BMP4_50ng/ml+CHIR_0.0uM+FGF8_0uM+PM_0uM+RA_0uM+SHH_0uM+XAV_0.0uM',
    'BMP4_50ng/ml+CHIR_0.2uM+FGF8_0uM+PM_0uM+RA_0uM+SHH_0uM+XAV_0.0uM',
    'BMP4_50ng/ml+CHIR_0.7uM+FGF8_0uM+PM_0uM+RA_0uM+SHH_0uM+XAV_0.0uM',
    'BMP4_50ng/ml+CHIR_1.5uM+FGF8_0uM+PM_0uM+RA_0uM+SHH_0uM+XAV_0.0uM',
    'BMP4_50ng/ml+CHIR_3.0uM+FGF8_0uM+PM_0uM+RA_0uM+SHH_0uM+XAV_0.0uM',
    'BMP4_50ng/ml+CHIR_0.0uM+FGF8_0uM+PM_0uM+RA_1000uM+SHH_0uM+XAV_0.0uM',
    'BMP4_50ng/ml+CHIR_0.0uM+FGF8_0uM+PM_0uM+RA_1uM+SHH_0uM+XAV_0.0uM',
    'BMP4_15ng/ml+CHIR_0.0uM+FGF8_0uM+PM_0uM+RA_0uM+SHH_0uM+XAV_5.0uM',
    'BMP4_15ng/ml+CHIR_0.0uM+FGF8_0uM+PM_0uM+RA_0uM+SHH_0uM+XAV_1.0uM',
    'BMP4_15ng/ml+CHIR_0.0uM+FGF8_0uM+PM_0uM+RA_0uM+SHH_0uM+XAV_0.0uM',
    'BMP4_15ng/ml+CHIR_0.0uM+FGF8_0uM+PM_0uM+RA_1000uM+SHH_0uM+XAV_0.0uM',
    'BMP4_15ng/ml+CHIR_0.0uM+FGF8_0uM+PM_0uM+RA_100uM+SHH_0uM+XAV_0.0uM',
    'BMP4_15ng/ml+CHIR_0.0uM+FGF8_0uM+PM_0uM+RA_10uM+SHH_0uM+XAV_0.0uM',
    'BMP4_15ng/ml+CHIR_0.0uM+FGF8_0uM+PM_0uM+RA_1uM+SHH_0uM+XAV_0.0uM',
    'BMP4_5ng/ml+CHIR_0.0uM+FGF8_0uM+PM_0uM+RA_0uM+SHH_0uM+XAV_5.0uM',
    'BMP4_5ng/ml+CHIR_0.0uM+FGF8_0uM+PM_0uM+RA_0uM+SHH_0uM+XAV_1.0uM',
    'BMP4_5ng/ml+CHIR_0.0uM+FGF8_10uM+PM_0uM+RA_0uM+SHH_0uM+XAV_0.0uM',
    'BMP4_5ng/ml+CHIR_0.0uM+FGF8_50uM+PM_0uM+RA_0uM+SHH_0uM+XAV_0.0uM',
    'BMP4_0ng/ml+CHIR_0.0uM+FGF8_0uM+PM_0uM+RA_1uM+SHH_15uM+XAV_0.0uM',
    'BMP4_0ng/ml+CHIR_0.0uM+FGF8_10uM+PM_0uM+RA_0uM+SHH_15uM+XAV_0.0uM',
    'BMP4_0ng/ml+CHIR_3.0uM+FGF8_100uM+PM_0uM+RA_0uM+SHH_500uM+XAV_0.0uM',
    'BMP4_0ng/ml+CHIR_3.0uM+FGF8_10uM+PM_0uM+RA_0uM+SHH_500uM+XAV_0.0uM',
    'BMP4_0ng/ml+CHIR_3.0uM+FGF8_50uM+PM_0uM+RA_0uM+SHH_500uM+XAV_0.0uM',
    'BMP4_50ng/ml+CHIR_3.0uM+FGF8_10uM+PM_0uM+RA_0uM+SHH_0uM+XAV_0.0uM',
    'BMP4_0ng/ml+CHIR_3.0uM+FGF8_0uM+PM_0uM+RA_1uM+SHH_500uM+XAV_0.0uM',
    'BMP4_0ng/ml+CHIR_3.0uM+FGF8_10uM+PM_0uM+RA_0uM+SHH_15uM+XAV_0.0uM',
    'BMP4_15ng/ml+CHIR_0.0uM+FGF8_100uM+PM_0uM+RA_0uM+SHH_0uM+XAV_0.0uM',
    'BMP4_0ng/ml+CHIR_0.0uM+FGF8_0uM+PM_0uM+RA_0uM+SHH_500uM+XAV_1.0uM',
    'BMP4_0ng/ml+CHIR_0.0uM+FGF8_0uM+PM_0uM+RA_10uM+SHH_150uM+XAV_0.0uM',
    'BMP4_0ng/ml+CHIR_3.0uM+FGF8_0uM+PM_0uM+RA_10uM+SHH_500uM+XAV_0.0uM',
    'BMP4_5ng/ml+CHIR_0.0uM+FGF8_0uM+PM_0uM+RA_0uM+SHH_0uM+XAV_0.0uM',
    'BMP4_5ng/ml+CHIR_0.2uM+FGF8_0uM+PM_0uM+RA_0uM+SHH_0uM+XAV_0.0uM',
    'BMP4_5ng/ml+CHIR_0.7uM+FGF8_0uM+PM_0uM+RA_0uM+SHH_0uM+XAV_0.0uM',
    'BMP4_5ng/ml+CHIR_1.5uM+FGF8_0uM+PM_0uM+RA_0uM+SHH_0uM+XAV_0.0uM',
    'BMP4_5ng/ml+CHIR_3.0uM+FGF8_0uM+PM_0uM+RA_0uM+SHH_0uM+XAV_0.0uM',
    'BMP4_5ng/ml+CHIR_0.0uM+FGF8_0uM+PM_0uM+RA_1000uM+SHH_0uM+XAV_0.0uM',
    'BMP4_5ng/ml+CHIR_0.0uM+FGF8_0uM+PM_0uM+RA_100uM+SHH_0uM+XAV_0.0uM',
    'BMP4_5ng/ml+CHIR_0.0uM+FGF8_0uM+PM_0uM+RA_10uM+SHH_0uM+XAV_0.0uM',
    'BMP4_5ng/ml+CHIR_0.0uM+FGF8_0uM+PM_0uM+RA_1uM+SHH_0uM+XAV_0.0uM',
    'BMP4_0ng/ml+CHIR_0.0uM+FGF8_0uM+PM_0uM+RA_0uM+SHH_0uM+XAV_5.0uM',
    'BMP4_0ng/ml+CHIR_0.0uM+FGF8_0uM+PM_0uM+RA_0uM+SHH_0uM+XAV_1.0uM',
    'BMP4_0ng/ml+CHIR_0.0uM+FGF8_10uM+PM_0uM+RA_0uM+SHH_500uM+XAV_0.0uM',
    'BMP4_0ng/ml+CHIR_0.0uM+FGF8_50uM+PM_0uM+RA_0uM+SHH_500uM+XAV_0.0uM',
    'BMP4_0ng/ml+CHIR_0.0uM+FGF8_100uM+PM_0uM+RA_0uM+SHH_500uM+XAV_0.0uM',
    'BMP4_0ng/ml+CHIR_0.0uM+FGF8_250uM+PM_0uM+RA_0uM+SHH_500uM+XAV_0.0uM',
    CONTROL,
    'BMP4_0ng/ml+CHIR_0.2uM+FGF8_0uM+PM_0uM+RA_0uM+SHH_0uM+XAV_0.0uM',
    'BMP4_0ng/ml+CHIR_0.7uM+FGF8_0uM+PM_0uM+RA_0uM+SHH_0uM+XAV_0.0uM',
    'BMP4_0ng/ml+CHIR_1.5uM+FGF8_0uM+PM_0uM+RA_0uM+SHH_0uM+XAV_0.0uM',
    'BMP4_0ng/ml+CHIR_3.0uM+FGF8_0uM+PM_0uM+RA_0uM+SHH_0uM+XAV_0.0uM',
    'BMP4_0ng/ml+CHIR_0.0uM+FGF8_0uM+PM_0uM+RA_1000uM+SHH_0uM+XAV_0.0uM',
    'BMP4_0ng/ml+CHIR_0.0uM+FGF8_0uM+PM_0uM+RA_100uM+SHH_0uM+XAV_0.0uM',
    'BMP4_0ng/ml+CHIR_0.0uM+FGF8_0uM+PM_0uM+RA_10uM+SHH_0uM+XAV_0.0uM',
    'BMP4_0ng/ml+CHIR_0.0uM+FGF8_0uM+PM_0uM+RA_1uM+SHH_0uM+XAV_0.0uM',
    'BMP4_0ng/ml+CHIR_0.0uM+FGF8_0uM+PM_0uM+RA_0uM+SHH_15uM+XAV_5.0uM',
]


def train_cocktails_v2(all_cocktails, n_train=None, seed=SEED):
    """SHH-stratified train whitelist, same size as v1, proportional balance.

    v1 was inherited from the notebook and is not stratified on anything. Across the
    full screen the SHH levels are close to balanced (104 / 24 / 27 / 24 / 27
    cocktails at 0 / 15 / 50 / 150 / 500), so the skew is entirely in the whitelist:

                       SHH=0   15   50  150  500
        v1 train          40    4    0    1   10
        v2 train          28    6    7    6    7   (largest-remainder proportional)

    Holding the train COUNT at v1's 55 keeps the two runs comparable in scale, so a
    difference in SHH response is attributable to balance rather than to training on
    more cocktails. Within a stratum the choice is a seeded permutation -- no
    preference over the other six factors, which stay roughly uniform by construction
    since the screen is a grid.

    CONTROL is forced in: the test build draws every frame-0 source from the TRAIN
    control cells, so a split without it produces an empty test set.
    """
    n_train = len(TRAIN_COCKTAILS) if n_train is None else n_train
    dose = {c: (float(re.search(r"(?:^|[_+])SHH_([0-9.]+)", c).group(1))
                if re.search(r"(?:^|[_+])SHH_([0-9.]+)", c) else 0.0)
            for c in all_cocktails}
    strata = {}
    for c in all_cocktails:
        strata.setdefault(dose[c], []).append(c)

    # largest-remainder allocation, so the per-stratum counts sum to exactly n_train
    total = len(all_cocktails)
    exact = {d: n_train * len(m) / total for d, m in strata.items()}
    take = {d: int(np.floor(v)) for d, v in exact.items()}
    for d in sorted(strata, key=lambda d: exact[d] - take[d], reverse=True):
        if sum(take.values()) >= n_train:
            break
        take[d] += 1

    rng = np.random.default_rng(seed)
    out = []
    for d in sorted(strata):
        members = sorted(strata[d])                    # sorted first => seed-reproducible
        if d == 0.0:
            members = [CONTROL] + [c for c in members if c != CONTROL]
            picked = members[:1] + list(rng.permutation(members[1:])[: take[d] - 1])
        else:
            picked = list(rng.permutation(members)[: take[d]])
        out.extend(picked)
    assert CONTROL in out and len(out) == n_train
    return sorted(out)


def load_panel_matrix():
    """Raw counts -> panel subset -> CP10K on the subset -> log1p (notebook order)."""
    panel = np.load(PANEL, allow_pickle=True).astype(str)
    f = h5py.File(RAW, "r")
    genes = f["var/_index"][:].astype(str)
    obs_index = f["obs/_index"][:].astype(str)
    n_cells = len(obs_index)

    pos = {g: i for i, g in enumerate(genes)}
    missing = [g for g in panel if g not in pos]
    assert not missing, f"panel genes absent from raw h5ad: {missing}"
    cols = np.array([pos[g] for g in panel])          # raw col -> panel order
    remap = np.full(len(genes), -1, dtype=np.int64)
    remap[cols] = np.arange(len(panel))

    X = f["X"]
    indptr = X["indptr"][:]
    data_ds, ind_ds = X["data"], X["indices"]
    blocks = []
    for start in range(0, n_cells, CHUNK):
        stop = min(start + CHUNK, n_cells)
        lo, hi = indptr[start], indptr[stop]
        dat = data_ds[lo:hi]
        ind = ind_ds[lo:hi]
        ptr = (indptr[start:stop + 1] - lo).astype(np.int64)
        newcol = remap[ind]
        keep = newcol >= 0
        rows = np.repeat(np.arange(stop - start), np.diff(ptr))
        newptr = np.concatenate([[0], np.cumsum(
            np.bincount(rows[keep], minlength=stop - start))]).astype(np.int64)
        blocks.append(sp.csr_matrix((dat[keep].astype(np.float32), newcol[keep], newptr),
                                    shape=(stop - start, len(panel))))
        if (start // CHUNK) % 10 == 0:
            print(f"  subset {stop}/{n_cells}", flush=True)
    f.close()
    Xp = sp.vstack(blocks, format="csr")
    del blocks

    # CP10K over the PANEL genes only, then log1p (matches the legacy pipeline)
    tot = np.asarray(Xp.sum(1)).ravel()
    tot[tot == 0] = 1.0
    Xp = sp.diags((1e4 / tot).astype(np.float32)) @ Xp
    Xp = Xp.tocsr()
    Xp.data = np.log1p(Xp.data).astype(np.float32)
    return Xp, panel, obs_index


def build_pairs(X, obs, groups, batch, frame0_pool=None, X0=None, obs0=None,
                no_replace=False):
    """groups: list of (label, ctrl_idx_array, treated_idx_array) over rows of X.

    frame0_pool/X0/obs0: if given, frame 0 is drawn from a SEPARATE matrix
    (the test build draws controls from the train split).

    no_replace: take min(batch, group size) DISTINCT treated cells instead of `batch`
    draws with replacement. The default with-replacement behaviour is kept for the v1
    and v2 splits so their zarrs stay reproducible, but it wastes rows at large batch
    -- the median (cocktail x cell type) group holds 15 cells, so batch=20 with
    replacement writes 20 rows carrying at most 15 distinct cells, and inference cost
    scales with rows. Used by MORPH_SPLIT=common, where the point is to measure each
    cocktail from as many distinct cells as it actually has.
    """
    if no_replace:
        n = sum(min(batch, len(t)) for _, _, t in groups)
    else:
        n = batch * len(groups)
    F = 2
    vid = np.zeros((n, F, X.shape[1]), dtype=np.float32)
    meta = {k: np.empty((n, F), dtype="U500") for k in
            ["stage", "species", "drug", "disease", "growth_factor",
             "real_cell_type", "neigh_graph"]}
    i = 0
    for _, ctrl_idx, trt_idx in groups:
        if no_replace:
            k = min(batch, len(trt_idx))
            picks = list(np.random.default_rng(SEED + i).permutation(trt_idx)[:k])
        else:
            picks = [None] * batch
        for t_pick in picks:
            c = random.choice(ctrl_idx)
            t = random.choice(trt_idx) if t_pick is None else t_pick
            if X0 is None:
                vid[i, 0] = X[c].toarray().ravel()
                mc = obs.iloc[c]
            else:
                vid[i, 0] = X0[c].toarray().ravel()
                mc = obs0.iloc[c]
            vid[i, 1] = X[t].toarray().ravel()
            mt = obs.iloc[t]
            for k in meta:
                meta[k][i, 0] = mc[k]
                meta[k][i, 1] = mt[k]
            i += 1
    assert i == n
    return vid, meta


def write_zarr(path, vid, meta):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    store = LocalStore(path)
    root = zarr.group(store=store, overwrite=True)
    comp = zarr.codecs.BloscCodec(cname="zstd", clevel=5,
                                  shuffle=zarr.codecs.BloscShuffle.shuffle)
    F, C = vid.shape[1], vid.shape[2]
    t0 = time.time()
    root.create_array("video", data=vid, chunks=(1, F, C), compressor=comp)
    print(f"  video {vid.shape} in {time.time() - t0:.1f}s", flush=True)
    for name, arr in meta.items():
        enc = np.char.encode(np.asarray(arr).astype(str), "utf-8")
        root.create_array(name, data=enc, chunks=(1, F))
    zarr.consolidate_metadata(store)
    print(f"  wrote {path}", flush=True)


def main():
    random.seed(SEED)
    np.random.seed(SEED)

    stage = os.environ.get("STAGE", "all")
    assert stage in ("all", "train", "test"), f"STAGE must be all|train|test, got {stage}"

    if os.path.exists(OUT_H5AD):
        print(f"reusing {OUT_H5AD}", flush=True)
        a = ad.read_h5ad(OUT_H5AD)
        X, panel, obs_index = a.X.tocsr(), a.var_names.values.astype(str), a.obs_names.values.astype(str)
        del a
    else:
        print("loading + normalizing on the new panel ...", flush=True)
        X, panel, obs_index = load_panel_matrix()
    print(f"X {X.shape} nnz={X.nnz}", flush=True)

    meta = pd.read_csv(META, index_col=0)
    assert (meta.index.values == obs_index).all()
    obs = pd.DataFrame(index=meta.index)
    obs["morphogen"] = meta["morphogen"].astype(str)
    obs["stage"] = "organoid culture day 10"
    obs["disease"] = "healthy"
    obs["drug"] = "none"
    obs["growth_factor"] = obs["morphogen"]
    obs["growth_factor2"] = "unknown"
    obs["species"] = "human"
    obs["neigh_graph"] = "none"
    obs["real_cell_type"] = meta["final_clustering"].astype(str)

    all_cocktails = sorted(set(obs["morphogen"]))
    if SPLIT == "v1":
        whitelist = TRAIN_COCKTAILS
    elif SPLIT == "v2":
        whitelist = train_cocktails_v2(all_cocktails)
    else:
        # COMMON: a shared scoring set for comparing a v1 checkpoint against a v2 one.
        # "train" here is the UNION of the two whitelists, so the test set is exactly
        # the cocktails held out by BOTH -- neither model has seen any of them. Both
        # models then see byte-identical inputs, which is what makes a paired
        # per-cocktail comparison valid; scored on their own zarrs they are measured
        # against DIFFERENT cell samples of the same cocktail (the real delta
        # correlates only 0.63 between the two samplings) and the pairing is broken.
        # No train zarr is written for this mode.
        whitelist = sorted(set(TRAIN_COCKTAILS) | set(train_cocktails_v2(all_cocktails)))
    obs["train"] = obs["morphogen"].isin(whitelist).astype(int)
    _sd = obs["morphogen"].map(
        lambda c: float(re.search(r"(?:^|[_+])SHH_([0-9.]+)", c).group(1))
        if re.search(r"(?:^|[_+])SHH_([0-9.]+)", c) else 0.0)
    _tr = obs["train"] == 1
    print(f"SPLIT={SPLIT}: {len(whitelist)} train cocktails; "
          f"SHH dose -> n_cocktails "
          f"{ {d: int(sum(1 for c in whitelist if float(re.search(r'(?:^|[_+])SHH_([0-9.]+)', c).group(1)) == d)) for d in (0.0, 15.0, 50.0, 150.0, 500.0)} }; "
          f"train cells with SHH>0 = {int((_tr & (_sd > 0)).sum())}/{int(_tr.sum())} "
          f"({100 * (_tr & (_sd > 0)).sum() / max(int(_tr.sum()), 1):.1f}%)", flush=True)
    print(f"train cells {int(obs.train.sum())} / {len(obs)}; "
          f"train cocktails {obs.loc[obs.train == 1, 'morphogen'].nunique()}", flush=True)

    if not os.path.exists(OUT_H5AD):
        ad.AnnData(X=X, obs=obs, var=pd.DataFrame(index=panel)).write(OUT_H5AD)
        print(f"wrote {OUT_H5AD}", flush=True)

    tr = np.where(obs.train.values == 1)[0]
    te = np.where(obs.train.values == 0)[0]
    Xtr, otr = X[tr], obs.iloc[tr].reset_index(drop=True)
    Xte, ote = X[te], obs.iloc[te].reset_index(drop=True)

    # ---------------- TRAIN: control -> treated within cell type -------------
    gf_tr = otr.growth_factor.values
    ct_tr = otr.real_cell_type.values
    ctrl_all = np.where(gf_tr == CONTROL)[0]
    groups = []
    for gfs in pd.unique(gf_tr):
        for ct in pd.unique(ct_tr):
            ci = ctrl_all[ct_tr[ctrl_all] == ct]
            ti = np.where((gf_tr == gfs) & (gf_tr != CONTROL) & (ct_tr == ct))[0]
            if len(ci) and len(ti):
                groups.append(((gfs, ct), ci, ti))
    if stage in ("all", "train") and SPLIT != "common":
        print(f"TRAIN: {len(groups)} (cocktail x cell type) groups "
              f"-> {len(groups) * TRAIN_BATCH} pairs", flush=True)
        vid, m = build_pairs(Xtr, otr, groups, TRAIN_BATCH)
        write_zarr(OUT_TRAIN, vid, m)
        del vid, m

    # ---------------- TEST: train-control -> held-out cocktail ---------------
    # Deviations (a) and (b) from the module docstring: control is cell-type-
    # matched, and treated cells come from THIS cocktail only.
    gf_te = ote.growth_factor.values
    ct_te = ote.real_cell_type.values
    tgroups = []
    for gfs in pd.unique(gf_te):
        if gfs == CONTROL:
            continue
        for ct in pd.unique(ct_te):
            ci = ctrl_all[ct_tr[ctrl_all] == ct]
            ti = np.where((gf_te == gfs) & (ct_te == ct))[0]
            if len(ci) and len(ti):
                tgroups.append(((gfs, ct), ci, ti))
    nr = SPLIT == "common"
    tb = int(os.environ.get("TEST_BATCH", TEST_BATCH))
    n_pairs = (sum(min(tb, len(t)) for _, _, t in tgroups) if nr
               else len(tgroups) * tb)
    print(f"TEST: {len(tgroups)} groups, batch {tb}"
          f"{' (distinct cells, no replacement)' if nr else ''} -> {n_pairs} pairs",
          flush=True)
    vid, m = build_pairs(Xte, ote, tgroups, tb, X0=Xtr, obs0=otr, no_replace=nr)
    write_zarr(OUT_TEST, vid, m)
    if nr:
        gf1 = m["growth_factor"][:, 1]
        per = pd.Series(gf1).value_counts()
        print(f"cells per cocktail: n={per.size} median {int(per.median())} "
              f"min {int(per.min())} max {int(per.max())}  (v1/v2 zarrs: ~106)", flush=True)


if __name__ == "__main__":
    main()
