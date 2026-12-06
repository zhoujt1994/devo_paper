#!/usr/bin/env python
"""Generated (cell type x stage x gene) pseudobulk table of one model, with the layout of the real table (step 6 of methods/2_13_temporal_gene_programs.md and step 3 of methods/2_14_celltype_specificity_scores.md).

Inputs:  <T34>/pseudobulk_real_<window>.npz (step 1 of methods/2_13_temporal_gene_programs.md; gives cell types, stages, genes);
         pred_<model>_<stage>_unknown.npy for every stage of the window after the first and seed_<model>_unknown.npz (the real
         seed cells of the run), both in <PRED>/<run_name>/t34/ for a Devo model or <BASE_PRED>/<method>/ for a comparison
         method (the folder is found from the file name; --pred_dir and --seed_file override it).
Outputs: <out_dir>/pseudobulk_gen_<window>_<tag>.npz; out_dir is <T34> (Tasks 3 and 4; read by laststep_metrics.py) unless
         the environment variable TD_OUTDIR names another folder (used for the files of Figure 2D and 2E).
Environment: DEVO_NO_CLIP_GEN=1 (set by the launchers) keeps the generated values unfloored.

Generated cells are grouped by the cell type of the REAL SEED CELL they descend
from (row i of every generated frame comes from row i of frame 0; the seed's cell
type is saved by run_inference_rollout.py --save_seed_meta). Under cond_mode=unknown
the model is given no cell-type token, so this is the honest "told" grouping -- not
a KNN assignment onto real target cells, which would be partly circular.

Column stages[0] of the generated matrix IS the real seed frame by construction
(the rollout starts there).

Usage:
  python build_pseudobulk_gen.py --window e125 --model v2u_hoct_symdrop_latae200r5_s42_tde125 --per_stage \
         --out_tag v2u_hoct_symdrop_latae200r5_s42_tde125
  python build_pseudobulk_gen.py --window late --model v2u_hoct_symdrop_latae200r5_s42_uonly_td95
"""
import os
import argparse
import numpy as np
import pandas as pd

import config as C

from gen_floor import floor_gen  # shared 0-floor for generated expression


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--window', default='late', choices=sorted(C.WINDOWS))
    ap.add_argument('--model', required=True,
                    help='rollout model tag; with --per_stage this is a TEMPLATE '
                         "containing '{stage}' (one independent run per target stage)")
    ap.add_argument('--per_stage', action='store_true',
                    help='DIRECT prediction mode: each target stage came from its own '
                         '2-stage run out of the window start, so read one prediction '
                         'file (and one seed file) per stage instead of one rollout.')
    ap.add_argument('--out_tag', default=None,
                    help='name for the output npz (defaults to --model)')
    ap.add_argument('--cond', default='unknown')
    ap.add_argument('--pred_dir', default=None,
                    help='folder of the prediction and seed files; default: found from the file name')
    ap.add_argument('--seed_file', default=None,
                    help='seed npz to use for every stage instead of <pred_dir>/seed_<model>_<cond>.npz (the comparison '
                         'methods of Tasks 3 and 4 start from the shared seed file of step 1 of methods/2_14_celltype_specificity_scores.md)')
    args = ap.parse_args()

    real = np.load(f'{C.OUT}/pseudobulk_real_{args.window}.npz', allow_pickle=True)
    cts = real['cell_types'].astype(str)
    stages = real['stages'].astype(str)
    genes = real['genes'].astype(str)
    K, T, G = real['mean'].shape

    def _dir(model, stage):
        return args.pred_dir or C.pred_dir_of(model, stage, args.cond)

    def _seed(model, stage=None):
        if args.seed_file:
            return np.load(args.seed_file, allow_pickle=True)
        return np.load(f'{_dir(model, stage or stages[1])}/seed_{model}_{args.cond}.npz', allow_pickle=True)

    models = ({s: args.model.format(stage=s) for s in stages[1:]} if args.per_stage
              else {s: args.model for s in stages[1:]})
    sm = _seed(models[stages[1]])
    seed_ct_lower = sm['seed_cell_type'].astype(str)      # zarr stores lowercased
    seed_expr = sm['seed_expr']
    if str(sm['start_stage']) != stages[0]:
        raise SystemExit(f"seed start stage {sm['start_stage']} != window start {stages[0]}")
    if args.per_stage:
        # The runs do NOT draw identical seed cells: utils.create_test_zarr samples with
        # random.choice, whose randomness consumption depends on the pool size, and the
        # second frame's pool differs per target stage. That is harmless here because
        # every row is a pseudobulk mean over ~1000 cells drawn from the SAME balanced
        # pool -- but the sampling noise floor is reported so it can't hide anything.
        comp0 = pd.Series(seed_ct_lower).value_counts()
        for s in stages[2:]:
            comp = pd.Series(_seed(models[s], s)['seed_cell_type'].astype(str)).value_counts()
            drift = (comp - comp0).abs().max() / comp0.max()
            same = float((_seed(models[s], s)['seed_cell_type'].astype(str)
                          == seed_ct_lower).mean())
            e95 = np.abs(_seed(models[s], s)['seed_expr'].mean(0) - seed_expr.mean(0)).mean()
            print(f'  seed pool {stages[1]} vs {s}: per-cell-type count drift '
                  f'{drift:.1%}, row-wise identity {same:.2f}, mean |delta| in the '
                  f'E9.5 pseudobulk {e95:.4f} lognorm (sampling noise floor)')

    lut = {c.lower(): i for i, c in enumerate(cts)}
    k_of_row = np.array([lut.get(c, -1) for c in seed_ct_lower])
    n_out = int((k_of_row < 0).sum())
    if n_out:
        print(f'  {n_out} rows have a seed cell type outside the panel (ignored)')

    frames = [seed_expr]
    for s in stages[1:]:
        p = f'{_dir(models[s], s)}/pred_{models[s]}_{s}_{args.cond}.npy'
        frames.append(floor_gen(np.load(p)))
        print(f'  loaded {p} {frames[-1].shape}')
    X = np.stack(frames, 1)                                # [N, T, G]
    if X.shape[2] != G:
        raise SystemExit(f'gene mismatch: predictions {X.shape[2]} vs real {G}')

    rng = np.random.default_rng(C.SEED)
    mean = np.full((K, T, G), np.nan, np.float32)
    rep = np.full((K, T, C.N_REPS, G), np.nan, np.float32)
    frac = np.full((K, T, G), np.nan, np.float32)
    ncell = np.zeros((K, T), np.int64)
    for k in range(K):
        rows = np.flatnonzero(k_of_row == k)
        ncell[k] = rows.size
        if rows.size < 30:      # at least 30 cells for a pseudobulk, the same cut as in the scorer of Tasks 1 and 2
            print(f'  [skip] {cts[k]}: only {rows.size} rollout rows')
            continue
        ra = rng.permutation(rows.size) % C.N_REPS
        for t in range(T):
            blk = X[rows, t, :]
            mean[k, t] = blk.mean(0)
            frac[k, t] = (blk > 0).mean(0)
            for r in range(C.N_REPS):
                rep[k, t, r] = blk[ra == r].mean(0)
        print(f'  {cts[k]}: {rows.size} rollout rows')

    tag = args.out_tag or args.model
    # TD_OUTDIR: write to another folder than <T34> (the files of Figure 2D and 2E must not be seen by laststep_metrics.py).
    _od = os.environ.get('TD_OUTDIR', C.OUT)
    os.makedirs(_od, exist_ok=True)
    out = f'{_od}/pseudobulk_gen_{args.window}_{tag}.npz'
    np.savez_compressed(out, mean=mean, rep=rep, frac=frac, ncell=ncell,
                        genes=genes, cell_types=cts, stages=stages,
                        model=tag, per_stage=args.per_stage, seed_is_real_frame=True)
    print(f'saved {out}')


if __name__ == '__main__':
    main()
