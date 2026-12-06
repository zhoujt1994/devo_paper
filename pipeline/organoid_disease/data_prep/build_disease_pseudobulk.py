#!/usr/bin/env python
"""Pseudobulk counts per replicate of the disease organoid atlas, for DESeq2 (step 2 of methods/3_05_glioblastoma_organoids.md).

The downloaded disease atlas has log-normalized values and no count layer. Integer counts are recovered per cell as
    count = expm1(x) / min over the positive entries of the cell of expm1(x)
which is exact when the smallest positive count of the cell is 1. The script measures, per cell, the fraction of recovered
values within 0.02 of an integer, keeps every non-empty cell, rounds only the pseudobulk sum, and prints the fraction of
cells with non-integer values per study.

Replicate unit = `sample` (a donor; for Li 2023 a 10x lane). One pseudobulk per (publication, sample, arm, cell type) and
one per (publication, sample, arm) with cell type "ALL". arm = display name of the disease, except Li 2023 where
arm = `condition` (knockout gene or Control2).

Inputs   $DEVO_PAPER_DATA/organoid_disease/hnoca/disease_atlas.h5ad   (downloaded; all 14,323 genes)
         disease_atlas_meta.csv (step 1 of methods/3_05_glioblastoma_organoids.md, path in modules/disease_common.py)
Output   $DEVO_PAPER_WORK/organoid_disease/disease/disease_pseudobulk.h5ad   (X = integer counts, groups x 14,323 genes)

    python pipeline/organoid_disease/data_prep/build_disease_pseudobulk.py
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import h5py
import scipy.sparse as sp
import anndata as ad

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "code"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "modules"))
from common.paths import DATA, WORK

import disease_common as C

H = WORK / "organoid_disease" / "disease"
SRC = DATA / "organoid_disease" / "hnoca" / "disease_atlas.h5ad"
CHUNK = 20000


def main():
    f = h5py.File(SRC, "r"); X = f["X"]; n, g = X.attrs["shape"]
    names = np.array([x.decode() if isinstance(x, bytes) else str(x) for x in f["obs"]["_index"][:]])
    vg = f["var"]; vkey = "_index" if "_index" in vg else list(vg.keys())[0]
    genes = np.array([x.decode() if isinstance(x, bytes) else str(x) for x in vg[vkey][:]])
    meta = C.load_atlas_meta().set_index("Unnamed: 0").reindex(names)
    assert meta["pub"].notna().all(), "atlas meta does not cover the h5ad rows"
    pub = meta["pub"].astype(str).values
    disp = meta["disease_display"].astype(str).values
    arm = np.where(pub == "Li, 2023", meta["condition"].astype(str).values, disp)
    ct = meta["annot_level_2_plus"].astype(str).values; samp = meta["sample"].astype(str).values
    key_ct = pd.Series(pub) + "\t" + samp + "\t" + arm + "\t" + ct
    key_all = pd.Series(pub) + "\t" + samp + "\t" + arm + "\tALL"
    codes_ct, lev_ct = pd.factorize(key_ct); codes_all, lev_all = pd.factorize(key_all)
    G = len(lev_ct) + len(lev_all)
    acc = sp.csr_matrix((G, g), dtype=np.float64)
    indptr = X["indptr"][:]; keep = np.ones(n, bool); exact = np.ones(n, bool)
    for a in range(0, n, CHUNK):
        b = min(n, a + CHUNK); lo, hi = indptr[a], indptr[b]
        d = X["data"][lo:hi].astype(np.float64); ix = X["indices"][lo:hi]; ip = indptr[a:b + 1] - lo
        e = np.expm1(d); e[d <= 0] = 0.0
        rows = np.repeat(np.arange(b - a), np.diff(ip))
        mn = np.full(b - a, np.inf); np.minimum.at(mn, rows[e > 0], e[e > 0])
        c = np.where(e > 0, e / mn[rows], 0.0)
        isint = np.abs(c - np.round(c)) < 0.02
        frac = np.bincount(rows, weights=isint, minlength=b - a) / np.maximum(np.diff(ip), 1)
        ok = np.isfinite(mn); keep[a:b] = ok; exact[a:b] = frac >= 0.99
        M = sp.csr_matrix((c, ix, ip), shape=(b - a, g))    # not rounded per cell; the pseudobulk SUM is rounded
        sel = np.where(ok)[0]
        for codes, off in ((codes_ct, 0), (codes_all, len(lev_ct))):
            A = sp.csr_matrix((np.ones(len(sel)), (codes[a:b][sel] + off, sel)), shape=(G, b - a))
            acc = acc + A @ M
        print(f"  {b}/{n}", flush=True)
    drop = pd.DataFrame({"empty_dropped": ~keep, "not_exact_integer_KEPT": ~exact & keep}).groupby(pub).mean()
    print("per study: fraction of empty cells (dropped) and of cells whose recovered counts are not integers (KEPT, approximate scale):\n", drop.round(4).to_string())
    lev = list(lev_ct) + list(lev_all)
    obs = pd.DataFrame([x.split("\t") for x in lev], columns=["pub", "sample", "arm", "ct"])
    ncell = np.concatenate([np.bincount(codes_ct[keep], minlength=len(lev_ct)), np.bincount(codes_all[keep], minlength=len(lev_all))])
    obs["n_cells"] = ncell; obs.index = [f"g{i}" for i in range(len(obs))]
    acc.data = np.round(acc.data)
    out = ad.AnnData(X=acc.tocsr().astype(np.float32), obs=obs, var=pd.DataFrame(index=genes))
    H.mkdir(parents=True, exist_ok=True)
    out.write_h5ad(f"{H}/disease_pseudobulk.h5ad", compression="gzip")
    panel = np.load(C.GENES, allow_pickle=True).astype(str)
    print(f"PB_DISEASE_DONE groups={len(obs)} genes={g} panel genes present={np.isin(panel, genes).sum()}/{len(panel)}")


if __name__ == "__main__":
    main()
