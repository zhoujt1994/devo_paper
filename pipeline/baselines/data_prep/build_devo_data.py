#!/usr/bin/env python
"""Data of the text-conditioned generators C2S and InstructCell, in the 1,925-gene panel (step 1 of
methods/2_11_baselines_text_generators.md).

  --mode corpus : raw-count training zarr -> one AnnData of single cells (raw counts). `--sample` trajectories
                  are sampled (numpy default_rng(1234)), the cells of all frames are grouped by (day, cell
                  type), duplicates within a group are removed and a group is capped at `--cap` cells. The
                  zarr holds the training stages only (mouse 13 stages, human 3). obs = day, cell_type,
                  organism. In the embryo benchmark this corpus has two uses: the slope and intercept of the
                  C2S rank-to-expression fit (gen_devo.py), and the metadata of the exemplar cell that
                  InstructCell is given (gen_ic_devo.py). It is not used to train a model that the paper reports.
  --mode gt     : one row per (cell type, day): the mean of log10(1 + counts / total * median total), where the
                  median is taken over all cells of all stages. Mouse: from the raw-count atlas of all 19
                  stages (the held-out stages included), mapped from Ensembl identifiers to the panel with
                  configs/mouse_ensembl_to_filt1925.json. The generators use this file ONLY as the list of
                  (cell type, day) prompts and of gene names; its values are not used by the benchmark.

The paper's files: `--mode corpus --species mouse` with the defaults (cap 2000, sample 120000; 125,606 cells)
and `--mode gt --species mouse` (443 groups, 19 stages).

Input   work/embryo/zarr_rawcount/devo_<species>_ot_training_data.zarr  (corpus; human gt)
        work/embryo/datasets/mouse_data/seurat_object_<stage>.h5ad         (mouse gt; raw counts, Ensembl identifiers)
        work/embryo/datasets/mouse_data/seurat_object_E4.5_processed.h5ad  (gene names of the panel)
Output  work/baselines/textgen/data/<species>_c2s_train_raw.h5ad, <species>_c2s_gt_adata.h5ad

Usage: python build_devo_data.py --mode corpus|gt --species mouse|human [--cap 2000] [--sample 120000]
"""
import os, json, argparse, numpy as np, anndata as ad, pandas as pd, zarr
from scipy import sparse
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "lib"))
import bpaths  # noqa: E402
import tg_paths as TGP  # noqa: E402

ZBASE = str(TGP.RAWCOUNT_ZARR_DIR)
SEURAT = str(bpaths.ATLAS_DIR / "mouse_data")
ENS_MAP = str(bpaths.CONFIGS / "mouse_ensembl_to_filt1925.json")
# gene names of the panel, in the order of the processed atlas (identical in every stage)
VOCAB = np.asarray(ad.read_h5ad(bpaths.atlas_h5ad("mouse", "E4.5"), "r").var_names).astype(str)
NG = len(VOCAB)
OUT = str(TGP.TG_DATA)
ORGANISM = {"mouse": "Mus musculus", "human": "Homo sapiens"}
SEED = 1234

# raw seurat file stage-token -> GT day label (all 19 available stages, incl heldout)
MOUSE_GT_STAGES = {
    "E3.5": "E3.5", "E4.5": "E4.5", "E5.25": "E5.25", "E5.5": "E5.5", "E6.25": "E6.25",
    "E6.5": "E6.5", "E6.75": "E6.75", "E7.0": "E7", "E7.25": "E7.25", "E7.5": "E7.5",
    "E7.75": "E7.75", "E8.0": "E8", "E8.25": "E8.25", "E8.5a": "E8.5a",
    "E9.5": "E9.5", "E10.5": "E10.5", "E11.5": "E11.5", "E12.5": "E12.5", "E13.5": "E13.5",
}


def dec(a):
    return np.array([x.decode() if isinstance(x, (bytes, bytearray)) else str(x) for x in a])


def stage_to_day(s):
    s = str(s).strip().lower()
    if s.startswith("embryonic day "):
        x = s.replace("embryonic day ", "")
        return {"8.5": "E8.5a", "8.55": "E8.5b"}.get(x, "E" + x)
    if s.startswith("carnegie stage "):
        return "CS" + s.replace("carnegie stage ", "").upper()
    return s


# ---------------- corpus (train zarr, dedup + cap) ----------------
def build_corpus(species, cap, sample):
    g = zarr.open(f"{ZBASE}/devo_{species}_ot_training_data.zarr", "r")
    vid = g["video"]; N, F, G = vid.shape
    stage = dec(g["stage"][:].reshape(-1)).reshape(N, F)
    rct = dec(g["real_cell_type"][:].reshape(-1)).reshape(N, F)
    day = np.vectorize(stage_to_day)(stage.reshape(-1)).reshape(N, F)
    rng = np.random.default_rng(SEED)
    S = min(sample, N)
    tr = np.sort(rng.choice(N, S, replace=False))
    print(f"  {species}: sampling {S}/{N} trajectories x {F} frames")
    # accumulate rows per (day,ct) group
    groups = {}
    BLK = 4000
    for b0 in range(0, S, BLK):
        tb = tr[b0:b0 + BLK]
        block = vid[tb]  # [b,F,G] uint16
        db = day[tb]; cb = rct[tb]
        for f in range(F):
            rows = block[:, f, :]
            keys = np.char.add(np.char.add(db[:, f], "||"), cb[:, f])
            for k in np.unique(keys):
                groups.setdefault(k, []).append(rows[keys == k])
        print(f"    scanned {min(b0+BLK,S)}/{S} traj", end="\r")
    print()
    Xs, obs_day, obs_ct = [], [], []
    for k, chunks in groups.items():
        rows = np.unique(np.concatenate(chunks, 0), axis=0)  # dedup within group
        if len(rows) > cap:
            rows = rows[rng.choice(len(rows), cap, replace=False)]
        d, c = k.split("||", 1)
        Xs.append(rows); obs_day += [d] * len(rows); obs_ct += [c] * len(rows)
    X = np.concatenate(Xs, 0)
    obs = pd.DataFrame({"day": obs_day, "cell_type": obs_ct, "organism": ORGANISM[species]})
    a = ad.AnnData(X=X.astype(np.float32), obs=obs)
    a.var_names = VOCAB
    os.makedirs(OUT, exist_ok=True)
    p = f"{OUT}/{species}_c2s_train_raw.h5ad"
    a.write_h5ad(p)
    print(f"  wrote {p}  shape={a.shape}  (dedup+cap {cap})")
    print("  per-day counts:\n", obs.day.value_counts().sort_index().to_string())


# ---------------- GT ----------------
def _norm_group_means(iter_blocks, target):
    """iter_blocks yields (Xdense[n,NG] raw, day[n], ct[n]); returns grouped means (CP+log10)."""
    gsum, gcnt = {}, {}
    for Xd, dd, cc in iter_blocks:
        tot = Xd.sum(1); nz = tot > 0
        Xn = np.zeros_like(Xd, dtype=np.float64)
        Xn[nz] = np.log10(1.0 + Xd[nz] / tot[nz, None] * target)
        for i in range(Xd.shape[0]):
            if not nz[i]:
                continue
            key = (cc[i], dd[i])
            if key not in gsum:
                gsum[key] = np.zeros(NG); gcnt[key] = 0
            gsum[key] += Xn[i]; gcnt[key] += 1
    keys = sorted(gsum)
    X = np.stack([gsum[k] / gcnt[k] for k in keys])
    obs = pd.DataFrame({"cell_type": [k[0] for k in keys], "day": [k[1] for k in keys],
                        "n_cells": [gcnt[k] for k in keys]})
    return X, obs


def _mouse_stage_out(tok, emap):
    """Load one raw seurat stage -> dense [n,NG] counts in devo vocab + cell_type labels."""
    f = f"{SEURAT}/seurat_object_{tok}.h5ad"
    if not os.path.exists(f):
        return None, None
    a = ad.read_h5ad(f)
    ens = list(a.var_names)
    rows_s = [p for p, e in enumerate(ens) if e in emap]
    cols_d = [emap[ens[p]] for p in rows_s]
    M = sparse.csr_matrix((np.ones(len(rows_s)), (rows_s, cols_d)), shape=(len(ens), NG))
    X = a.X if sparse.issparse(a.X) else sparse.csr_matrix(a.X)
    out = np.asarray((X @ M).todense())  # [n,NG]
    ct = dec(a.obs["cell_type"].values.astype(str))
    return out, ct


def build_gt_mouse():
    emap = json.load(open(ENS_MAP))  # ensembl -> column index in 1925
    # pass 1: global median of per-cell totals (one stage at a time, freed after)
    totals = []
    for tok in MOUSE_GT_STAGES:
        out, _ = _mouse_stage_out(tok, emap)
        if out is None:
            print(f"  skip missing {tok}"); continue
        totals.append(out.sum(1)); del out
        print(f"  pass1 {tok} totals done", flush=True)
    tt = np.concatenate(totals)
    target = float(np.median(tt[tt > 0]))
    print(f"  mouse GT median total = {target:.1f}")
    # pass 2: reload, normalize, accumulate group means (one stage at a time)
    def blocks():
        for tok, day in MOUSE_GT_STAGES.items():
            out, ct = _mouse_stage_out(tok, emap)
            if out is None:
                continue
            yield out, np.array([day] * out.shape[0]), ct
            del out
    X, obs = _norm_group_means(blocks(), target)
    a = ad.AnnData(X=X.astype(np.float32), obs=obs); a.var_names = VOCAB
    os.makedirs(OUT, exist_ok=True)
    p = f"{OUT}/mouse_c2s_gt_adata.h5ad"; a.write_h5ad(p)
    print(f"  wrote {p}  groups={a.shape[0]} days={sorted(set(obs.day))}")


def build_gt_human():
    g = zarr.open(f"{ZBASE}/devo_human_ot_training_data.zarr", "r")
    vid = g["video"]; N, F, G = vid.shape
    stage = dec(g["stage"][:].reshape(-1)).reshape(N, F)
    rct = dec(g["real_cell_type"][:].reshape(-1)).reshape(N, F)
    day = np.vectorize(stage_to_day)(stage.reshape(-1)).reshape(N, F)
    BLK = 3000
    # pass1 median
    tot = []
    for b0 in range(0, N, BLK):
        blk = vid[b0:min(b0 + BLK, N)].reshape(-1, G).astype(np.float64)
        t = blk.sum(1); tot.append(t[t > 0])
    target = float(np.median(np.concatenate(tot)))
    print(f"  human GT median total = {target:.1f}")
    def blocks():
        for b0 in range(0, N, BLK):
            b1 = min(b0 + BLK, N)
            Xd = vid[b0:b1].reshape(-1, G).astype(np.float64)
            yield Xd, day[b0:b1].reshape(-1), rct[b0:b1].reshape(-1)
    X, obs = _norm_group_means(blocks(), target)
    a = ad.AnnData(X=X.astype(np.float32), obs=obs); a.var_names = VOCAB
    os.makedirs(OUT, exist_ok=True)
    p = f"{OUT}/human_c2s_gt_adata.h5ad"; a.write_h5ad(p)
    print(f"  wrote {p}  groups={a.shape[0]} days={sorted(set(obs.day))}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", required=True, choices=["corpus", "gt"])
    ap.add_argument("--species", required=True, choices=["mouse", "human"])
    ap.add_argument("--cap", type=int, default=2000)
    ap.add_argument("--sample", type=int, default=120000)
    a = ap.parse_args()
    if a.mode == "corpus":
        build_corpus(a.species, a.cap, a.sample)
    elif a.species == "mouse":
        build_gt_mouse()
    else:
        build_gt_human()
