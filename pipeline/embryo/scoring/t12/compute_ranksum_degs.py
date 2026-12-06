"""Temporal genes of every mouse stage pair, from real cells only (step 1 of methods/2_06_expression_change_scores.md).

For a (target, source) pair, every gene is tested between the cells of the two stages with the Wilcoxon rank-sum test; the
genes are ranked by the absolute value of the statistic. The scorer of Tasks 1 and 2 reads the 50 top genes.

  --mode global (default)  all cells of each stage     -> eval_paths.DEGS/<source>_<target>.npz (keys top, stats) and .npy (top)
  --mode perct             within each cell type that has at least 20 cells at both stages
                                                       -> eval_paths.DEGS_PERCT/<source>_<target>.pkl
                                                          {cell type: {top, stats, n_src, n_tgt}}
Pairs: all seen and held-out pairs of stages.py, or --pairs target:source,... . Mouse only: for zebrafish the scorer
computes the temporal genes of a pair itself with the same test (top_temporal_degs in analyze_comprehensive.py).

Inputs:  eval_paths.ATLAS/mouse_data/seurat_object_<stage>_processed.h5ad
Outputs: see above. An existing file is kept unless --overwrite is given.

    python compute_ranksum_degs.py
    python compute_ranksum_degs.py --mode perct
"""
import os
import sys
import pickle
import argparse
import numpy as np
import anndata as ad
from scipy.stats import ranksums

from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "inference"))
import eval_paths as P  # noqa: E402
from stages import SEEN_PAIRS, HELDOUT_PAIRS  # noqa: E402

H5AD_DIR = str(P.ATLAS / 'mouse_data')
OUTDIR_GLOBAL = str(P.DEGS)
OUTDIR_PERCT = str(P.DEGS_PERCT)
MIN_CT_CELLS = 20  # a cell type needs at least this many cells at both stages


def load_real(stage):
    p = f'{H5AD_DIR}/seurat_object_{stage}_processed.h5ad'
    a = ad.read_h5ad(p, 'r').to_memory()
    X = a.X.toarray() if hasattr(a.X, 'toarray') else np.array(a.X)
    ct = a.obs['cell_type'].astype(str).str.lower().values
    return np.asarray(X, dtype=np.float32), ct


def ranksum_stats(source_X, target_X):
    G = source_X.shape[1]
    stats = np.zeros(G, dtype=np.float64)
    for g in range(G):
        try:
            stats[g] = ranksums(target_X[:, g], source_X[:, g]).statistic
        except Exception:
            stats[g] = 0.0
    return np.nan_to_num(stats, nan=0.0)


def write_global(source, target, cond_X, true_X, ntop):
    out_npz = f'{OUTDIR_GLOBAL}/{source}_{target}.npz'
    stats = ranksum_stats(cond_X, true_X)
    top = np.argsort(-np.abs(stats))[:ntop]
    np.savez(out_npz, top=top.astype(np.int64), stats=stats.astype(np.float64))
    np.save(f'{OUTDIR_GLOBAL}/{source}_{target}.npy', top.astype(np.int64))
    return out_npz, top


def write_perct(source, target, cond_X, cond_ct, true_X, true_ct, ntop,
                min_cells=MIN_CT_CELLS):
    """One pkl per pair: {ct_name_lower: {'top': (ntop,), 'stats': (G,),
    'n_src': int, 'n_tgt': int}}."""
    os.makedirs(OUTDIR_PERCT, exist_ok=True)
    out_pkl = f'{OUTDIR_PERCT}/{source}_{target}.pkl'
    shared_cts = sorted(set(cond_ct) & set(true_ct))
    result = {}
    for ct in shared_cts:
        src_mask = cond_ct == ct
        tgt_mask = true_ct == ct
        n_src, n_tgt = int(src_mask.sum()), int(tgt_mask.sum())
        if n_src < min_cells or n_tgt < min_cells:
            continue
        stats = ranksum_stats(cond_X[src_mask], true_X[tgt_mask])
        top = np.argsort(-np.abs(stats))[:ntop]
        result[ct] = {
            'top': top.astype(np.int64),
            'stats': stats.astype(np.float64),
            'n_src': n_src,
            'n_tgt': n_tgt,
        }
    with open(out_pkl, 'wb') as f:
        pickle.dump(result, f)
    return out_pkl, list(result.keys())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--mode', default='global', choices=['global', 'perct'])
    ap.add_argument('--ntop', type=int, default=50)
    ap.add_argument('--min_cells', type=int, default=MIN_CT_CELLS,
                    help='Per-CT mode: skip CTs with fewer cells on either side.')
    ap.add_argument('--pairs', default='',
                    help='Comma-sep list "target:source,..." (default: all).')
    ap.add_argument('--overwrite', action='store_true')
    args = ap.parse_args()

    os.makedirs(OUTDIR_GLOBAL, exist_ok=True)
    os.makedirs(OUTDIR_PERCT, exist_ok=True)

    if args.pairs:
        all_pairs = []
        for tok in args.pairs.split(','):
            t, s = tok.strip().split(':')
            all_pairs.append((t, s))
    else:
        all_pairs = sorted(set(SEEN_PAIRS) | set(HELDOUT_PAIRS))

    real_cache = {}
    for target, source in all_pairs:
        if args.mode == 'global':
            out = f'{OUTDIR_GLOBAL}/{source}_{target}.npz'
        else:
            out = f'{OUTDIR_PERCT}/{source}_{target}.pkl'
        if os.path.exists(out) and not args.overwrite:
            print(f'skip (cached): {out}', flush=True)
            continue
        print(f'=== {args.mode}: {target} <- {source} ===', flush=True)
        if source not in real_cache:
            real_cache[source] = load_real(source)
        if target not in real_cache:
            real_cache[target] = load_real(target)
        cond_X, cond_ct = real_cache[source]
        true_X, true_ct = real_cache[target]
        if args.mode == 'global':
            path, top = write_global(source, target, cond_X, true_X, args.ntop)
            print(f'  wrote {path}  top5={top[:5].tolist()}')
        else:
            path, written = write_perct(source, target, cond_X, cond_ct,
                                         true_X, true_ct, args.ntop,
                                         min_cells=args.min_cells)
            print(f'  wrote {path}  n_cts={len(written)}')
            print(f'    CTs: {written[:5]}{"..." if len(written)>5 else ""}')


if __name__ == '__main__':
    main()
