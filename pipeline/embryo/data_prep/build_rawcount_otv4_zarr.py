#!/usr/bin/env python
"""Raw-count mirror of the all-time-point zarrs, for the ZINB ablation arm (step 5 of methods/2_03_embryo_conditions_and_training_data.md).

The OT step is not repeated. The all-time-point zarr keeps neither raw counts nor a cell index, so every frame is traced back to
its cell: the float32 bytes of each processed cell vector are hashed, each zarr frame is looked up in the hash table of its stage
(ties are resolved by exact comparison), and the raw counts of the matched cell are written. Raw counts are brought to the
1,925-gene layout by summing the genes that map to the same panel gene.

Output  $DEVO_PAPER_WORK/embryo/zarr_rawcount/devo_<species>_ot_alltime_data.zarr
  - video: raw counts, shape (N, T, 1925); uint16 when every count is at most 65,535, otherwise uint32 (see below)
  - stage, species, real_cell_type, drug, disease, growth_factor, neigh_graph copied from the source (NOT `split`: step 5 of methods/2_03_embryo_conditions_and_training_data.md)
Input   $DEVO_PAPER_WORK/embryo/zarr/devo_<species>_ot_alltime_data.zarr                      (step 2 of methods/2_02_embryo_ot_trajectories.md)
        raw and processed stage files under $DEVO_PAPER_WORK/embryo/datasets/ and $DEVO_PAPER_WORK/embryo/e85b/
        $DEVO_PAPER_WORK/embryo/gene_maps/{mouse,zebrafish}_ensembl_to_filt1925.json           (step 4 of methods/2_03_embryo_conditions_and_training_data.md)

Counts above 65,535. The mouse data hold 35 such entries in 24 cells of the training stages E5.5, E6.25 and E6.5 (and 1 entry
in 1 cell of the held-out stage E5.25); zebrafish and human hold none. The script stops if a count is negative or not an integer. It counts the entries
above 65,535 per stage and prints them. It then stores the true counts and widens the array to uint32 (the data
loader of the Devo package converts the array to float32, so the wider type does not change what a model reads). A species
without such counts gives a uint16 array.

Known property of the stored zarrs, kept as it is: the mouse frames labelled "embryonic day 8.5" and "embryonic day 8.55" (E8.5a
and E8.5b) are not in STAGE_LONG_TO_SHORT below (which expects "8.5a" and "8.5b"), so they are skipped with a warning and stay
zero. Neither frame is a training frame of any model of the paper (E8.5a is held out, E8.5b is excluded).
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "code"))
from common.paths import WORK

import numpy as np
import scanpy as sc
import scipy.sparse as sp
import zarr

DS = str(WORK / "embryo" / "datasets")
E85B = str(WORK / "embryo" / "e85b")
GENE_MAPS = str(WORK / "embryo" / "gene_maps")
SRC_DIR = str(WORK / "embryo" / "zarr")
DST_DIR = str(WORK / "embryo" / "zarr_rawcount")
ZARR_PATTERN = "devo_{species}_ot_alltime_data.zarr"
FILTERED_GENES_PATH = f"{DS}/filtered_genes.npy"

MOUSE_RAW_DIR = f"{DS}/mouse_data"
ZF_RAW_DIR = f"{DS}/zebrafish_data"
HUMAN_RAW_PATHS = {
    "mtx": f"{DS}/human_data/GSE157329_raw_counts.mtx.gz",
    "cells": f"{DS}/human_data/GSE157329_cell_annotate.txt.gz",
    "genes": f"{DS}/human_data/GSE157329_gene_annotate.txt.gz",
}

MOUSE_RAW_OVERRIDES = {
    "E8.5b": f"{E85B}/seurat_object_E8.5b.h5ad",
}
MOUSE_PROC_OVERRIDES = {
    "E8.5b": f"{E85B}/seurat_object_E8.5b_processed.h5ad",
}

# Long zarr-format stage label -> short stage name used in filenames
STAGE_LONG_TO_SHORT = {}
for s in ["E3.5", "E4.5", "E5.25", "E5.5", "E6.25", "E6.5", "E6.75",
         "E7.0", "E7.25", "E7.5", "E7.75", "E8.0", "E8.25", "E8.5a", "E8.5b",
         "E9.5", "E10.5", "E11.5", "E12.5", "E13.5"]:
    num = s[1:]
    STAGE_LONG_TO_SHORT[f"embryonic day {num}"] = s
STAGE_LONG_TO_SHORT["embryonic day 7"] = "E7.0"
STAGE_LONG_TO_SHORT["embryonic day 8"] = "E8.0"

for s in ["hpf3.3", "hpf3.8", "hpf4.3", "hpf4.8", "hpf5.3", "hpf6", "hpf7",
          "hpf8", "hpf9", "hpf10", "hpf11", "hpf12", "hpf14", "hpf18", "hpf24"]:
    STAGE_LONG_TO_SHORT[f"hours postfertilization {s[3:]}"] = s

for s in ["CS12", "CS13-14", "CS15-16"]:
    STAGE_LONG_TO_SHORT[f"carnegie stage {s[2:]}"] = s


def aggregate_to_filt(X_raw, ens_to_filt, n_filt=1925):
    """Sum raw counts across paralogs into the 1925-gene human-symbol layout."""
    # X_raw: (N_cells, N_raw_genes), sparse or dense
    # ens_to_filt: {col_idx_in_raw -> col_idx_in_filt}
    if not isinstance(X_raw, sp.csr_matrix):
        X_raw = sp.csr_matrix(X_raw)
    # Build a (N_raw, N_filt) projection matrix (column aggregator)
    rows = list(ens_to_filt.keys())
    cols = [ens_to_filt[r] for r in rows]
    data = np.ones(len(rows), dtype=np.float32)
    proj = sp.csr_matrix((data, (rows, cols)), shape=(X_raw.shape[1], n_filt))
    X_filt = X_raw @ proj  # (N_cells, N_filt)
    return X_filt  # sparse


UINT16_MAX = 65535


def check_counts(X_dense, where):
    """Stop if the matrix is not a matrix of counts; return the mask of the entries that do not fit in uint16."""
    if X_dense.size and (X_dense.min() < 0 or not np.array_equal(X_dense, np.rint(X_dense))):
        raise ValueError(f"{where}: the raw matrix holds negative or non-integer values; it is not a matrix of raw counts")
    return X_dense > UINT16_MAX


def build_fingerprint_dict(X_proc):
    """Hash each cell's processed expression vector (float32 bytes) → list of indices."""
    # Convert to float32 since zarr stores float32 (must match for exact byte hash)
    if sp.issparse(X_proc):
        X_proc = X_proc.toarray()
    X_proc = X_proc.astype(np.float32)
    fp = {}
    for i in range(X_proc.shape[0]):
        h = hash(X_proc[i].tobytes())
        fp.setdefault(h, []).append(i)
    return fp, X_proc


def load_mouse_stage_with_filt_map(stage, filt_genes_path):
    """Load mouse (proc, raw_filt) for a stage. Returns (X_proc f32, X_raw_filt csr, n_cells)."""
    proc_path = MOUSE_PROC_OVERRIDES.get(
        stage, os.path.join(MOUSE_RAW_DIR, f"seurat_object_{stage}_processed.h5ad"))
    raw_path = MOUSE_RAW_OVERRIDES.get(
        stage, os.path.join(MOUSE_RAW_DIR, f"seurat_object_{stage}.h5ad"))
    a_proc = sc.read_h5ad(proc_path)
    a_raw = sc.read_h5ad(raw_path)
    assert a_proc.n_obs == a_raw.n_obs, f"cell-count mismatch at {stage}: {a_proc.n_obs} vs {a_raw.n_obs}"

    with open(f"{GENE_MAPS}/mouse_ensembl_to_filt1925.json") as f:
        ens_to_filt = json.load(f)
    raw_var_to_idx = {g: i for i, g in enumerate(a_raw.var_names)}
    col_map = {raw_var_to_idx[ens]: idx for ens, idx in ens_to_filt.items() if ens in raw_var_to_idx}
    return a_proc.X, a_raw.X, col_map, a_proc.n_obs


def load_zebrafish_stage_with_filt_map(stage):
    proc_path = os.path.join(ZF_RAW_DIR, f"seurat_object_{stage}_processed.h5ad")
    raw_path = os.path.join(ZF_RAW_DIR, f"seurat_object_{stage}.h5ad")
    a_proc = sc.read_h5ad(proc_path)
    a_raw = sc.read_h5ad(raw_path)
    assert a_proc.n_obs == a_raw.n_obs

    with open(f"{GENE_MAPS}/zebrafish_ensembl_to_filt1925.json") as f:
        ens_to_filt = json.load(f)
    raw_var_to_idx = {g: i for i, g in enumerate(a_raw.var_names)}
    col_map = {raw_var_to_idx[ens]: idx for ens, idx in ens_to_filt.items() if ens in raw_var_to_idx}
    return a_proc.X, a_raw.X, col_map, a_proc.n_obs


def load_human_with_filt_map(filt_genes):
    """Human is single-file mtx. Load whole thing, aggregate to 1925."""
    import pandas as pd
    a_proc = sc.read_h5ad(f"{DS}/human_data/human_embryo_processed.h5ad")
    a_raw = sc.read_mtx(HUMAN_RAW_PATHS["mtx"]).T
    cells = pd.read_csv(HUMAN_RAW_PATHS["cells"], sep="\t")
    genes = pd.read_csv(HUMAN_RAW_PATHS["genes"], sep="\t")
    a_raw.obs = cells
    a_raw.var_names = genes["gene_short_name"].astype(str).values
    assert a_raw.n_obs == a_proc.n_obs

    # For human, var_names are already human symbols. Build column map.
    filt_to_idx = {g: i for i, g in enumerate(filt_genes)}
    col_map = {}
    for j, g in enumerate(a_raw.var_names):
        idx = filt_to_idx.get(str(g))
        if idx is not None:
            # Multiple raw rows could map to same idx (paralogs); allow lists later via sparse sum
            col_map.setdefault(j, idx)
            # Note: if duplicates, this keeps first; sparse aggregator handles correctly
    return a_proc.X, a_raw.X, col_map, a_proc.n_obs


def process_species(species):
    print(f"\n{'='*60}\nProcessing {species}\n{'='*60}", flush=True)

    _pat = ZARR_PATTERN
    src_zarr_path = os.path.join(SRC_DIR, _pat.format(species=species))
    dst_zarr_path = os.path.join(DST_DIR, _pat.format(species=species))
    os.makedirs(DST_DIR, exist_ok=True)
    if os.path.exists(dst_zarr_path):
        import shutil
        shutil.rmtree(dst_zarr_path)

    src = zarr.open_group(src_zarr_path, mode="r")
    N, T, G = src["video"].shape
    print(f"  source shape: ({N}, {T}, {G})", flush=True)
    assert G == 1925, f"unexpected gene dim: {G}"

    dst_store = zarr.storage.LocalStore(dst_zarr_path)
    dst = zarr.group(store=dst_store, zarr_format=2)
    write_chunk = 64
    # The array `video` is created after all stages are read, when it is known whether every count fits in uint16.

    # Copy metadata
    for key in ["stage", "species", "real_cell_type", "drug", "disease",
                "growth_factor", "neigh_graph"]:
        if key in src:
            arr = src[key]
            dst_arr = dst.create_array(key, shape=arr.shape, dtype=arr.dtype,
                                       chunks=arr.chunks, overwrite=True)
            for s in range(0, arr.shape[0], 10000):
                e = min(s + 10000, arr.shape[0])
                dst_arr[s:e] = arr[s:e]
            print(f"  copied metadata: {key} {arr.shape}", flush=True)

    # Load all stages we'll need by scanning the unique stage labels
    stages_arr = src["stage"][:]  # (N, T) bytes
    if stages_arr.dtype.kind == "S":
        stages_arr = np.char.decode(stages_arr, encoding="utf-8")
    unique_stages_long = sorted(set(stages_arr.flatten()))
    print(f"  unique stage labels: {len(unique_stages_long)}", flush=True)

    filt_genes = np.load(FILTERED_GENES_PATH, allow_pickle=True)

    # Load entire source video into memory ONCE (avoids re-reading per stage).
    # mouse: 400,000 * 20 * 1925 * 4 bytes = 62 GB, plus a uint16 output buffer of 31 GB.
    print(f"  loading entire source video into RAM ({N*T*G*4/1e9:.1f} GB)...", flush=True)
    t_load = time.time()
    video_full = src["video"][:]  # (N, T, G) float32
    print(f"    done in {time.time()-t_load:.1f}s", flush=True)

    # Also pre-allocate the destination as a numpy buffer so we can batch write
    # (zarr per-element writes are also slow). The buffer holds the low 16 bits of every count.
    print(f"  allocating output buffer ({N*T*G*2/1e9:.1f} GB uint16)...", flush=True)
    video_out_buf = np.zeros((N, T, G), dtype=np.uint16)

    nomatch_count = 0
    total_frames_at_stage = 0
    # Entries above 65,535: (trajectory indices, frame indices, gene column, true count), one item per (cell, gene).
    over_patches = []
    over_report = []      # (stage, cells of the stage file, entries of the stage file, frames in the zarr, entries in the zarr)
    for stage_long in unique_stages_long:
        short = STAGE_LONG_TO_SHORT.get(stage_long)
        if short is None:
            print(f"    WARN: unknown stage label '{stage_long}', skipping", flush=True)
            continue
        mask = (stages_arr == stage_long)
        n_at = int(mask.sum())
        if n_at == 0:
            continue
        total_frames_at_stage += n_at
        t0 = time.time()
        print(f"  {species}/{short}: {n_at} frames", flush=True)
        if species == "mouse":
            X_proc, X_raw, col_map, n_cells = load_mouse_stage_with_filt_map(short, FILTERED_GENES_PATH)
        elif species == "zebrafish":
            X_proc, X_raw, col_map, n_cells = load_zebrafish_stage_with_filt_map(short)
        elif species == "human":
            X_proc, X_raw, col_map, n_cells = load_human_with_filt_map(filt_genes)
        else:
            raise ValueError(species)

        X_raw_filt = aggregate_to_filt(X_raw, col_map)
        X_counts = np.asarray(X_raw_filt.todense())
        over_mask = check_counts(X_counts, f"{species}/{short}")
        # Low 16 bits of every count: the count itself when it is at most 65,535. The entries of over_mask are restored
        # from over_patches when the array is written.
        X_raw_filt_dense = np.mod(X_counts, 65536).astype(np.uint16)
        fp, X_proc_f32 = build_fingerprint_dict(X_proc)
        print(f"    fingerprint dict built ({len(fp)} unique / {n_cells} cells), "
              f"data loaded in {time.time()-t0:.1f}s", flush=True)

        # Vectorized lookup: for each (i, t) at this stage, hash the video vector
        # and map to cell_idx; gather raw counts.
        positions = np.where(mask)
        ii = positions[0]; tt = positions[1]
        # Flat view of relevant video frames (n_at, G), already in memory
        frames = video_full[ii, tt, :]  # (n_at, G) float32
        # Hash each frame's bytes
        t_hash = time.time()
        # numpy has no fast hash of bytes. Use a simple integer hash by
        # checksumming as int64 view of all 1925 floats.
        # For now, use python hash on .tobytes() in a loop; bottleneck if huge.
        cell_idx_arr = np.full(n_at, -1, dtype=np.int64)
        for k in range(n_at):
            h = hash(frames[k].tobytes())
            candidates = fp.get(h)
            if candidates is None:
                continue
            if len(candidates) == 1:
                cell_idx_arr[k] = candidates[0]
            else:
                # disambiguate by exact compare
                for c in candidates:
                    if np.array_equal(X_proc_f32[c], frames[k]):
                        cell_idx_arr[k] = c
                        break
        unmatched = (cell_idx_arr < 0).sum()
        nomatch_count += int(unmatched)
        print(f"    hashed/matched {n_at} frames in {time.time()-t_hash:.1f}s, unmatched={unmatched}", flush=True)

        # Write raw counts in bulk via fancy indexing
        valid = cell_idx_arr >= 0
        if valid.any():
            video_out_buf[ii[valid], tt[valid], :] = X_raw_filt_dense[cell_idx_arr[valid]]
        if over_mask.any():
            oc, og = np.where(over_mask)
            n_fr = n_en = 0
            for c in np.unique(oc):
                ks = np.where(cell_idx_arr == c)[0]
                n_fr += len(ks)
                for g in og[oc == c]:
                    over_patches.append((ii[ks], tt[ks], int(g), int(X_counts[c, g])))
                    n_en += len(ks)
            over_report.append((short, len(np.unique(oc)), len(oc), n_fr, n_en))
            print(f"    NOTICE {short}: {len(oc)} entries in {len(np.unique(oc))} cells of the stage file exceed {UINT16_MAX} "
                  f"(largest {int(X_counts.max())}); they are in {n_fr} frames of the zarr ({n_en} entries)", flush=True)
        print(f"    {short} done in {time.time()-t0:.1f}s, cumulative unmatched: {nomatch_count}", flush=True)
        del X_proc, X_raw, X_raw_filt, X_raw_filt_dense, X_counts, over_mask, fp, X_proc_f32

    # Bulk-write to zarr in chunks
    print(f"\n  bulk-writing output zarr...", flush=True)
    t_write = time.time()
    widen = bool(over_patches)
    out_dtype = np.uint32 if widen else np.uint16
    video_raw = dst.create_array("video", shape=(N, T, G), dtype=out_dtype,
                                 chunks=(write_chunk, T, G), overwrite=True)
    cw = 10000
    for s in range(0, N, cw):
        e = min(s + cw, N)
        block = video_out_buf[s:e]
        if widen:
            block = block.astype(np.uint32)
            for p_i, p_t, p_g, p_val in over_patches:
                m = (p_i >= s) & (p_i < e)
                block[p_i[m] - s, p_t[m], p_g] = p_val
        video_raw[s:e] = block
        if (s // cw) % 5 == 0:
            print(f"    written {e}/{N}", flush=True)
    print(f"  zarr write done in {time.time()-t_write:.1f}s", flush=True)

    print(f"\n  TOTAL: processed {total_frames_at_stage} frames, nomatch: {nomatch_count} "
          f"({100*nomatch_count/max(total_frames_at_stage,1):.3f}%)", flush=True)
    n_over_frames = sum(r[3] for r in over_report)
    n_over_entries = sum(r[4] for r in over_report)
    if not over_report:
        print(f"  counts: no count exceeds {UINT16_MAX}; video is uint16", flush=True)
    else:
        print(f"  counts: {n_over_entries} entries in {n_over_frames} frames exceed {UINT16_MAX} "
              f"(stages {', '.join(r[0] for r in over_report)}); the true counts are stored, video is uint32", flush=True)
    print(f"  Output: {dst_zarr_path}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--species", type=str, default="all",
                    choices=["mouse", "zebrafish", "human", "all"])
    args = ap.parse_args()
    species_list = ["mouse", "zebrafish", "human"] if args.species == "all" else [args.species]
    for sp_ in species_list:
        process_species(sp_)


if __name__ == "__main__":
    main()
