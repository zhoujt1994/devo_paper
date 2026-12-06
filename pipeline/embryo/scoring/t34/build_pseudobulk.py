#!/usr/bin/env python
"""Real (cell type x stage x gene) pseudobulk table of one stage window (step 1 of methods/2_13_temporal_gene_programs.md).

Inputs:  processed mouse atlas, <ATLAS>/mouse_data/seurat_object_<stage>_processed.h5ad for every stage of the window
         (config.WINDOWS), cell types of config.CELL_TYPES.
Outputs: <T34>/pseudobulk_real_<window>.npz. The `late` file is source_data/embryo/pseudobulk_real_late.npz; the `e125`
         file (written with --n_reps 6) gives the cell type and stage grid of the generated pseudobulk files of Tasks 3 and 4.

For every (cell type, stage) in a window we store, over the 1925-gene shared panel
(log-normalised, i.e. the model's own expression space):
  mean[ct, stage, gene]        mean lognorm expression over all cells
  rep [ct, stage, rep, gene]   mean over each of N_REPS disjoint random cell subsets
  frac[ct, stage, gene]        fraction of cells with expression > 0
  ncell[ct, stage]             cells used

Pseudo-replicates exist because the late TOME stages have no embryo-level
replicates (obs['sample'] is constant per stage), so a cell-level test would call
every gene significant at n ~ 4e4. All downstream statistics use the replicates.

Usage:  python build_pseudobulk.py --window late
        python build_pseudobulk.py --window e125 --n_reps 6
"""
import argparse
import os
import numpy as np
import anndata

import config as C

CHUNK = 20000


MIN_CELLS = C.MIN_CELLS


def stage_pseudobulk(stage, cell_types, rng):
    path = C.H5AD.format(stage=stage)
    ad = anndata.read_h5ad(path, 'r')
    ct_all = ad.obs['cell_type'].astype(str).values
    G = ad.shape[1]
    var_names = np.asarray(ad.var_names, dtype=object)

    K, R = len(cell_types), C.N_REPS
    mean = np.full((K, G), np.nan, np.float32)
    rep = np.full((K, R, G), np.nan, np.float32)
    frac = np.full((K, G), np.nan, np.float32)
    ncell = np.zeros(K, np.int64)

    X = ad.file['X']
    for k, ct in enumerate(cell_types):
        idx = np.flatnonzero(ct_all == ct)
        ncell[k] = idx.size
        if idx.size < MIN_CELLS:
            print(f'  [skip] {stage} {ct}: {idx.size} cells (< {MIN_CELLS})', flush=True)
            continue
        idx = np.sort(idx)
        # assign each cell to a pseudo-replicate
        rassign = rng.permutation(idx.size) % R

        tot = np.zeros(G, np.float64)
        det = np.zeros(G, np.float64)
        rtot = np.zeros((R, G), np.float64)
        rn = np.zeros(R, np.int64)
        for s in range(0, idx.size, CHUNK):
            sl = idx[s:s + CHUNK]
            blk = np.asarray(X[sl, :], dtype=np.float32)
            tot += blk.sum(0)
            det += (blk > 0).sum(0)
            ra = rassign[s:s + CHUNK]
            for r in range(R):
                m = ra == r
                if m.any():
                    rtot[r] += blk[m].sum(0)
                    rn[r] += int(m.sum())
        mean[k] = (tot / idx.size).astype(np.float32)
        frac[k] = (det / idx.size).astype(np.float32)
        for r in range(R):
            if rn[r] > 0:
                rep[k, r] = (rtot[r] / rn[r]).astype(np.float32)
        print(f'  {stage} {ct}: {idx.size} cells (reps {rn.tolist()})', flush=True)

    del ad
    return mean, rep, frac, ncell, var_names


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--window', default='late', choices=sorted(C.WINDOWS))
    ap.add_argument('--n_reps', type=int, default=None,
                    help='override config N_REPS. Worth raising for a 2-timepoint '
                         'window, where the across-stage F test has only df1=1, '
                         'df2=T*(R-1)=4 at R=3 and is therefore underpowered.')
    args = ap.parse_args()
    if args.n_reps:
        C.N_REPS = args.n_reps
        print(f'N_REPS={C.N_REPS}')

    global MIN_CELLS
    MIN_CELLS = C.MIN_CELLS_BY_WINDOW[args.window]
    stages = C.WINDOWS[args.window]
    cts = C.CELL_TYPES[args.window]
    rng = np.random.default_rng(C.SEED)

    means, reps, fracs, ncells = [], [], [], []
    var_names = None
    for stage in stages:
        print(f'[{stage}]', flush=True)
        m, r, f, n, vn = stage_pseudobulk(stage, cts, rng)
        if var_names is None:
            var_names = vn
        elif not np.array_equal(var_names, vn):
            raise SystemExit(f'gene panel mismatch at {stage}')
        means.append(m); reps.append(r); fracs.append(f); ncells.append(n)

    # -> [ct, stage, ...]
    mean = np.stack(means, 1)
    rep = np.stack(reps, 1)
    frac = np.stack(fracs, 1)
    ncell = np.stack(ncells, 1)

    bad = [(cts[k], stages[t]) for k in range(len(cts)) for t in range(len(stages))
           if not np.isfinite(mean[k, t, 0])]
    if bad:
        print('\nWARNING: dropped (cell type, stage) combos:', bad, flush=True)

    os.makedirs(C.OUT, exist_ok=True)
    out = f'{C.OUT}/pseudobulk_real_{args.window}.npz'
    np.savez_compressed(out, mean=mean, rep=rep, frac=frac, ncell=ncell,
                        genes=var_names.astype(str), cell_types=np.array(cts),
                        stages=np.array(stages))
    print(f'\nsaved {out}  mean{mean.shape} rep{rep.shape}', flush=True)


if __name__ == '__main__':
    main()
