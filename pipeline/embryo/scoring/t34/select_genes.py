#!/usr/bin/env python
"""Temporal gene selection and grouping into shared / restricted / cell-type-specific rows (step 2 of methods/2_13_temporal_gene_programs.md).

Runs on real data only; the generated panel reuses the layout that this script writes. The functions `bh` and `anova_p` and
the thresholds FRAC_MIN and FDR are also imported by select_nonmono.py and laststep_metrics.py.

Inputs:  <T34>/pseudobulk_real_<window>.npz (step 1 of methods/2_13_temporal_gene_programs.md).
Outputs: <T34>/layout_<window><suffix>.npz and <T34>/selected_genes_<window><suffix>.csv. With `--window late --per_block 7`
         the layout is source_data/embryo/layout_late_top7.npz.

Per (gene, cell type) test:
  expressed    max over stages of detection fraction >= FRAC_MIN
  amplitude    amp = max_t mean - min_t mean >= AMP_MIN         (lognorm units)
  significance one-way ANOVA across stages on the N_REPS pseudo-replicates
               (df1 = T-1, df2 = T*(R-1)), BH-FDR over genes within each cell type
  -> D[gene, ct] = "temporally dynamic in this cell type";  ndyn = D.sum(cell types)

Row tiers (ndyn is smoothly distributed, so three tiers are natural):
  1 SHARED      ndyn >= SHARED_FRAC*K and the per-cell-type temporal profiles agree
                (mean pairwise Pearson >= CONCORD_MIN). Split into up / down /
                transient by correlation of the mean profile with developmental day,
                each ordered by peak (or trough) time.
  2 RESTRICTED  2 <= ndyn < SHARED_FRAC*K: shared by a subset of cell types
                (lineage modules). Ordered by hierarchical clustering of the binary
                membership pattern so modules are contiguous.
  3 SPECIFIC    ndyn == 1: one row block per cell type, blocks in the same order as
                the column blocks, so specific genes read as a staircase.

Usage: python select_genes.py --window late --per_block 7
"""
import argparse
import numpy as np
import pandas as pd
from scipy import stats
from scipy.cluster.hierarchy import linkage, leaves_list
from scipy.spatial.distance import pdist

import config as C

FRAC_MIN = 0.10
AMP_MIN = 0.40
FDR = 0.05
SHARED_FRAC = 0.75
CONCORD_MIN = 0.50
SHARED_PER_SHAPE = 18     # rows per shared sub-block (up / down / transient)
N_RESTRICTED = 40         # rows in the restricted tier
SPECIFIC_PER_CT = 7       # rows per cell-type-specific block
MIN_SPECIFIC = 3          # cell types with fewer unique genes get no specific block


def bh(p):
    p = np.asarray(p, float)
    n = p.size
    order = np.argsort(p)
    ranked = p[order] * n / np.arange(1, n + 1)
    ranked = np.minimum.accumulate(ranked[::-1])[::-1]
    out = np.empty(n)
    out[order] = np.clip(ranked, 0, 1)
    return out


def anova_p(rep):
    """rep: [T, R, G] pseudo-replicate means -> (p, F) per gene."""
    T, R, G = rep.shape
    grand = rep.reshape(-1, G).mean(0)
    gm = rep.mean(1)
    ssb = R * ((gm - grand) ** 2).sum(0)
    ssw = ((rep - gm[:, None, :]) ** 2).sum((0, 1))
    df1, df2 = T - 1, T * (R - 1)
    with np.errstate(divide='ignore', invalid='ignore'):
        F = (ssb / df1) / (ssw / df2)
    p = stats.f.sf(F, df1, df2)
    p[~np.isfinite(F)] = 1.0
    return p, F


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--window', default='late', choices=sorted(C.WINDOWS))
    ap.add_argument('--all_genes', action='store_true',
                    help='keep EVERY significant gene in each block instead of the '
                         'per-block caps (writes layout_<window>_all.npz)')
    ap.add_argument('--per_block', type=int, default=0,
                    help='use the SAME cap N for every block -- shared up/down/transient, '
                         'restricted and each cell-type block (writes '
                         'layout_<window>_topN.npz). Default 0 keeps the per-tier caps '
                         '(18 shared / 40 restricted / 7 specific).')
    args = ap.parse_args()
    if args.all_genes and args.per_block:
        raise SystemExit('--all_genes and --per_block are mutually exclusive')
    global SHARED_PER_SHAPE, N_RESTRICTED, SPECIFIC_PER_CT
    if args.all_genes:
        SHARED_PER_SHAPE = N_RESTRICTED = SPECIFIC_PER_CT = 10 ** 9
    elif args.per_block:
        SHARED_PER_SHAPE = N_RESTRICTED = SPECIFIC_PER_CT = args.per_block
    sfx = ('_all' if args.all_genes
           else f'_top{args.per_block}' if args.per_block else '')

    z = np.load(f'{C.OUT}/pseudobulk_real_{args.window}.npz', allow_pickle=True)
    mean, rep, frac = z['mean'], z['rep'], z['frac']
    genes = z['genes'].astype(str)
    cts = z['cell_types'].astype(str)
    stages = z['stages'].astype(str)
    K, T, G = mean.shape
    days = np.array([C.DAY[s] for s in stages])
    print(f'{args.window}: {K} cell types x {T} stages x {G} genes')

    # ---- per-cell-type temporal test ------------------------------------
    amp = mean.max(1) - mean.min(1)
    expressed = frac.max(1) >= FRAC_MIN
    qval = np.ones((K, G))
    for k in range(K):
        qval[k] = bh(anova_p(rep[k])[0])
    D = (qval < FDR) & (amp >= AMP_MIN) & expressed
    ndyn = D.sum(0)
    print('dynamic genes per cell type:')
    for k in range(K):
        print(f'  {cts[k]:32s} {D[k].sum():5d}')

    # ---- per-(gene, cell type) temporal profile, z-scored over stages ----
    sd = mean.std(1, keepdims=True)
    zprof = np.divide(mean - mean.mean(1, keepdims=True), sd,
                      out=np.zeros_like(mean), where=sd > 1e-9)          # [K,T,G]

    mean_prof = np.zeros((G, T))
    for g in range(G):
        if ndyn[g]:
            mean_prof[g] = zprof[D[:, g], :, g].mean(0)
    r_day = np.array([stats.pearsonr(mean_prof[g], days)[0] if mean_prof[g].std() > 1e-9
                      else 0.0 for g in range(G)])

    # ---- tier 1: shared -------------------------------------------------
    need = int(np.ceil(SHARED_FRAC * K))
    concord = np.full(G, np.nan)
    for g in np.flatnonzero(ndyn >= 2):
        P = zprof[D[:, g], :, g]
        Cm = np.corrcoef(P)
        concord[g] = np.nanmean(Cm[np.triu_indices(Cm.shape[0], 1)])
    shared = (ndyn >= need) & (concord >= CONCORD_MIN)

    shape = np.full(G, '', dtype=object)
    shape[shared & (r_day >= 0.5)] = 'shared_up'
    shape[shared & (r_day <= -0.5)] = 'shared_down'
    shape[shared & (np.abs(r_day) < 0.5)] = 'shared_transient'

    # ---- tiers 2 and 3 --------------------------------------------------
    restricted = (ndyn >= 2) & (ndyn < need) | ((ndyn >= need) & ~shared)
    specific = ndyn == 1
    owner = np.where(specific, np.argmax(D, 0), -1)

    print(f'\nshared {shared.sum()} (up {(shape=="shared_up").sum()}, '
          f'down {(shape=="shared_down").sum()}, transient {(shape=="shared_transient").sum()})'
          f'   restricted {restricted.sum()}   specific {specific.sum()}'
          f'   not dynamic {(ndyn==0).sum()}')
    print('uniquely-dynamic genes per cell type:')
    for k in range(K):
        print(f'  {cts[k]:32s} {(owner == k).sum():4d}')

    # ---- pick + order rows ----------------------------------------------
    rows = []

    def add(idx, block):
        for g in idx:
            tier = 'shared' if block.startswith('shared') else block.split(':')[0]
            rows.append(dict(gene=genes[g], gi=int(g), block=block, tier=tier,
                             ndyn=int(ndyn[g]), amp_max=float(amp[:, g].max()),
                             concord=float(concord[g]), r_day=float(r_day[g]),
                             dyn_cts=';'.join(cts[D[:, g]])))

    amp_dyn = np.array([amp[D[:, g], g].mean() if ndyn[g] else 0.0 for g in range(G)])

    MIN_BLOCK = 3   # blocks with fewer rows are dropped (a 1-row block is noise)
    for blk, mask, peak in (
            ('shared_up', shape == 'shared_up', np.argmax(mean_prof, 1)),
            ('shared_down', shape == 'shared_down', np.argmin(mean_prof, 1)),
            ('shared_transient', shape == 'shared_transient', np.argmax(mean_prof, 1))):
        idx = np.flatnonzero(mask)
        if idx.size < MIN_BLOCK:
            print(f'  [no {blk} block] {idx.size} genes')
            continue
        idx = idx[np.argsort(-amp_dyn[idx])][:SHARED_PER_SHAPE]
        rows_idx = idx[np.argsort(peak[idx], kind='stable')]
        add(rows_idx, blk)

    # restricted: order by clustering the binary membership pattern
    idx = np.flatnonzero(restricted)
    idx = idx[np.argsort(-amp_dyn[idx])][:N_RESTRICTED]
    if idx.size > 2:
        pat = D[:, idx].T.astype(float)
        Zl = linkage(pdist(pat, metric='jaccard'), method='average')
        idx = idx[leaves_list(Zl)]
    add(idx, 'restricted')

    for k in range(K):
        idx = np.flatnonzero(owner == k)
        if idx.size < MIN_SPECIFIC:
            print(f'  [no specific block] {cts[k]} ({idx.size} unique genes)')
            continue
        idx = idx[np.argsort(-amp[k, idx])][:SPECIFIC_PER_CT]
        idx = idx[np.argsort(np.argmax(zprof[k][:, idx], 0), kind='stable')]
        add(idx, f'specific:{cts[k]}')

    df = pd.DataFrame(rows)
    df.to_csv(f'{C.OUT}/selected_genes_{args.window}{sfx}.csv', index=False)
    np.savez_compressed(
        f'{C.OUT}/layout_{args.window}{sfx}.npz',
        gene_order=df['gene'].values.astype(str), gene_index=df['gi'].values.astype(int),
        block=df['block'].values.astype(str), tier=df['tier'].values.astype(str),
        cell_types=cts, stages=stages, genes=genes,
        D=D, amp=amp, ndyn=ndyn, qval=qval, concord=concord, r_day=r_day,
        shared=shared, restricted=restricted, specific=specific, owner=owner,
        shape=shape.astype(str))
    print(f'\nselected {len(df)} rows -> selected_genes_{args.window}{sfx}.csv / '
          f'layout_{args.window}{sfx}.npz')
    print(df.groupby('block', sort=False).size().to_string())


if __name__ == '__main__':
    main()
