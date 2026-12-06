#!/usr/bin/env python
"""Per-(study, day) cache of the real organoid cells (helper module and command line; step 1 of methods/3_03_organoid_benchmark_comparison_methods.md).

The real cells of one study are read once and the quantities that the floors and other steps need are stored per day:

    pb        [n_ct, 1925]  mean expression per cell type (cell types with >= MIN_CELLS cells)
    ct_names  [n_ct]        those cell types
    ct_counts [n_ct]        real cells per cell type
    pop       [1925]        mean expression over all cells of the day
    n_cells                 number of cells of the day
    ref_pc    [n, 50]       real cells in the space of the first 50 principal components (after scaling)
    ref_ct    [n]           their labels
    sc_mean / sc_scale / pca_comp / pca_mean     scaler and PCA, to project generated cells into the same space
    cov / sep               number of cell types and between / within variance of the real cells

Every real cell of the day is used (no subsampling). Expression is log1p of counts scaled to 10,000 per cell, 1,925 genes.
The file name carries the study, the day, the cell basis (`all` = every cell) and a hash of (atlas file path, size,
modification time, normalization target, count layer, cell-type column, basis), so that a cache of another basis or
vocabulary is never served.

Inputs   the atlas file of each study, through organoid_common (ORGANOID_CONFIG, load_organoid_adata, load_stage_matrix)
Outputs  $DEVO_PAPER_WORK/organoid_disease/organoid_score_cache/<study>_d<day>_<basis>_<hash>.npz

    python modules/organoid_cache.py --build --study brain_tre      # build the days of one study that are missing
    python modules/organoid_cache.py --verify --study brain_tre     # exit 1 if a day is missing
    from organoid_cache import load; c = load("brain_tre", 30)
"""
import argparse
import hashlib
import os
import sys

from pathlib import Path

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "code"))
from common.paths import WORK

CACHE = str(WORK / "organoid_disease" / "organoid_score_cache")
MIN_CELLS = 30
N_PC = 50
VAR_CAP = 8000          # subsample for the separation statistic, as ct_diversity does


def _ensure_registered(study):
    """Register the study families that organoid_common adds on demand (register_d2, merge_pending_ot)
    before ORGANOID_CONFIG is read."""
    import organoid_common as _OC
    if study in _OC.ORGANOID_CONFIG:
        return
    for fn in ("register_d2", "merge_pending_ot"):
        f = getattr(_OC, fn, None)
        if f is None:
            continue
        try:
            f(verbose=False) if fn == "merge_pending_ot" else f()
        except TypeError:
            f()
        if study in _OC.ORGANOID_CONFIG:
            return

def _key(cfg, basis):
    """Content hash of the inputs, so that a cache of another atlas file, vocabulary or basis is never served."""
    p = cfg["h5ad"]
    st = os.stat(p)
    import organoid_common as OC
    h = hashlib.md5()
    h.update(p.encode())
    h.update(str(st.st_size).encode())
    h.update(str(int(st.st_mtime)).encode())
    h.update(str(OC.NORM_TARGET).encode())
    h.update(str(cfg.get("count_layer", "")).encode())
    # the cell-type column is part of the key: a cache built with another vocabulary has other pseudobulks
    h.update(str(cfg.get("ct_col", "")).encode())
    h.update(basis.encode())
    h.update(b"nosub")            # content is built from EVERY cell (subsample=False)
    return h.hexdigest()[:10]


def path(study, day, basis=None):
    import organoid_common as OC
    _ensure_registered(study)
    basis = basis or os.environ.get("DEVO_ORG_REAL_BASIS", "all")
    cfg = dict(OC.ORGANOID_CONFIG[study])
    cfg["split_key"] = basis
    return os.path.join(CACHE, f"{study}_d{day}_{basis}_{_key(cfg, basis)}.npz")


def _diversity(X, lab, rng=None):
    """coverage = #CTs with >= MIN_CELLS; separation = between/within variance. Mirrors
    analyze_comprehensive.ct_diversity so the cached reference matches what the scorer expects."""
    lab = np.asarray(lab)
    cts = [c for c in set(lab.tolist()) if (lab == c).sum() >= MIN_CELLS]
    cov = len(cts)
    if cov < 2:
        return cov, float("nan")
    if len(X) > VAR_CAP:
        rng = rng or np.random.default_rng(0)
        sub = rng.choice(len(X), VAR_CAP, replace=False)
        Xs, ls = X[sub], lab[sub]
    else:
        Xs, ls = X, lab
    cts_s = [c for c in cts if (ls == c).sum() >= MIN_CELLS]
    if len(cts_s) < 2:
        return cov, float("nan")
    m = np.isin(ls, cts_s)
    Xu, lu = Xs[m], ls[m]
    cen = np.vstack([Xu[lu == c].mean(0) for c in cts_s])
    between = cen.var(0).sum()
    within = np.mean([Xu[lu == c].var(0).sum() for c in cts_s])
    return cov, float(between / within) if within > 0 else float("nan")


def build_study(study, basis="all", force=False):
    """Read this study's cells ONCE; write one npz per day."""
    import organoid_common as OC
    from sklearn.decomposition import PCA
    from sklearn.preprocessing import StandardScaler

    os.makedirs(CACHE, exist_ok=True)
    _ensure_registered(study)
    cfg = dict(OC.ORGANOID_CONFIG[study])
    cfg["split_key"] = basis
    days = OC.study_days(study)
    todo = [d for d in days if force or not os.path.exists(path(study, d, basis))]
    if not todo:
        print(f"  {study}: cache complete ({len(days)} days)", flush=True)
        return 0
    print(f"  {study}: building {len(todo)}/{len(days)} days (basis={basis})", flush=True)
    adata = OC.load_organoid_adata(cfg)                      # the one expensive read
    genes = [str(g) for g in np.load(OC.GENE_LIST_PATH, allow_pickle=True)]
    n = 0
    for day in todo:
        X, ct = OC.load_stage_matrix(adata, day, gene_list=genes, config=cfg, subsample=False)
        X = np.asarray(X, dtype=np.float32)
        ct = np.asarray(ct)
        names, counts = np.unique(ct, return_counts=True)
        keep = names[counts >= MIN_CELLS]
        pb = (np.vstack([X[ct == c].mean(0) for c in keep]) if len(keep)
              else np.zeros((0, X.shape[1]), np.float32))
        # KNN reference: scale -> PCA, stored so generated cells can be projected identically
        sc_ = StandardScaler().fit(X)
        npc = int(min(N_PC, X.shape[1] - 1, X.shape[0] - 1))
        pca = PCA(n_components=npc, random_state=0).fit(sc_.transform(X))
        ref_pc = pca.transform(sc_.transform(X)).astype(np.float32)
        cov, sep = _diversity(X, ct)
        np.savez_compressed(
            path(study, day, basis),
            genes=np.asarray(genes), pb=pb.astype(np.float32),
            ct_names=keep.astype(str), ct_counts=counts[counts >= MIN_CELLS],
            all_ct_names=names.astype(str), all_ct_counts=counts,
            pop=X.mean(0).astype(np.float32), n_cells=np.int64(len(X)),
            ref_pc=ref_pc, ref_ct=ct.astype(str),
            sc_mean=sc_.mean_.astype(np.float32), sc_scale=sc_.scale_.astype(np.float32),
            pca_comp=pca.components_.astype(np.float32),
            pca_mean=pca.mean_.astype(np.float32),
            cov=np.float64(cov), sep=np.float64(sep),
        )
        n += 1
        print(f"    d{day}: {len(X)} cells, {len(keep)} CTs >= {MIN_CELLS}, "
              f"{os.path.getsize(path(study, day, basis))/2**20:.1f} MB", flush=True)
    return n


_MEM = {}


def load(study, day, basis=None):
    """Serve one (study, day) cache. Raises if the file is absent (there is no fallback to the atlas file)."""
    basis = basis or os.environ.get("DEVO_ORG_REAL_BASIS", "all")
    k = (study, day, basis)
    if k in _MEM:
        return _MEM[k]
    p = path(study, day, basis)
    if not os.path.exists(p):
        raise FileNotFoundError(
            f"no scoring cache for {study} d{day} basis={basis}\n"
            f"  expected {p}\n"
            f"  build it: python {__file__} --build --study {study}")
    d = dict(np.load(p, allow_pickle=False))
    _MEM[k] = d
    return d


def assign_ct(gen_X, cache, k=15):
    """Cell types for generated cells: project with the cached scaler+PCA, then EXACT k-NN
    majority vote against the cached reference.

    The search is an exact k-d tree over the 50 principal components; the tree is built once per (study, day).
    """
    from scipy.spatial import cKDTree
    g = (np.asarray(gen_X, np.float32) - cache["sc_mean"]) / cache["sc_scale"]
    g = (g - cache["pca_mean"]) @ cache["pca_comp"].T
    ref, lab = np.ascontiguousarray(cache["ref_pc"]), cache["ref_ct"]
    kk = int(min(k, len(ref)))
    tree = cache.get("_tree")
    if tree is None:
        tree = cKDTree(ref)
        cache["_tree"] = tree                       # reused across models scored on this day
    _, nb = tree.query(g, k=kk, workers=-1)
    nb = np.atleast_2d(nb)
    uniq, inv = np.unique(lab, return_inverse=True)
    lb = inv[nb]
    off = lb + np.arange(lb.shape[0])[:, None] * uniq.size
    cnt = np.bincount(off.ravel(), minlength=lb.shape[0] * uniq.size).reshape(-1, uniq.size)
    return uniq[cnt.argmax(1)].astype(str)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--build", action="store_true")
    ap.add_argument("--verify", action="store_true")
    ap.add_argument("--study", default=None)
    ap.add_argument("--basis", default=os.environ.get("DEVO_ORG_REAL_BASIS", "all"))
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    import organoid_common as OC
    studies = [a.study] if a.study else list(OC.KSWEEP_STUDIES)
    if a.build:
        tot = sum(build_study(s, a.basis, a.force) for s in studies)
        print(f"built {tot} (study, day) caches in {CACHE}")
    if a.verify:
        miss = 0
        for s in studies:
            for d in OC.study_days(s):
                if not os.path.exists(path(s, d, a.basis)):
                    print(f"  MISSING {s} d{d}"); miss += 1
        print(f"verify: {miss} missing")
        sys.exit(1 if miss else 0)


if __name__ == "__main__":
    main()
