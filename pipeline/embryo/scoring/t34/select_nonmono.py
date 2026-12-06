#!/usr/bin/env python
"""Selection of non-monotone (up-then-down or down-then-up) gene and cell type pairs from real data (step 3 of
methods/2_13_temporal_gene_programs.md).

Inputs:  <T34>/pseudobulk_real_<window>.npz (step 1 of methods/2_13_temporal_gene_programs.md).
Outputs: <T34>/layout_nonmono_<window><suffix>.npz and <T34>/events_nonmono_<window><suffix>.csv. With
         `--window late --mode reversal_last --all_genes` the layout is source_data/embryo/layout_nonmono_late_rev_all.npz.

A linear-in-time model cannot produce an interior extremum, so these genes are the
sharp test of whether the generator learned non-linear temporal dynamics rather than
interpolation between endpoints.

An "event" is a (gene, cell type) pair whose real profile over the window has an
interior extremum:
    peak  i* = argmax over interior stages, rise = p[i*]-p[0], fall = p[i*]-p[-1]
    dip   i* = argmin over interior stages, drop = p[0]-p[i*], climb = p[-1]-p[i*]
    amplitude = min(rise, fall) >= DELTA          (lognorm units)
and the same ordering must hold in EVERY pseudo-replicate (kills noise peaks), on
top of the same expression / ANOVA-FDR filters used by select_genes.py.

Events are grouped into row blocks by direction x extremum stage, deduplicated to the
strongest cell type per (gene, direction), and capped per block.

Usage: python select_nonmono.py --window late --mode reversal_last --all_genes
"""
import argparse
import numpy as np
import pandas as pd

import config as C
from select_genes import bh, anova_p, FRAC_MIN, FDR

DELTA = 0.30          # min of (rise, fall) in lognorm units
PER_BLOCK = 12        # events kept per (direction, extremum stage) block


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--window', default='late', choices=sorted(C.WINDOWS))
    ap.add_argument('--delta', type=float, default=DELTA)
    ap.add_argument('--per_block', type=int, default=PER_BLOCK)
    ap.add_argument('--mode', default='any', choices=['any', 'reversal_last'],
                    help="'any' = interior extremum at any stage. 'reversal_last' = the "
                         'reversal happens AT THE LAST timepoint: monotone up through '
                         'the second-to-last stage then down at the last one (and the '
                         'mirror image). For the late window the last stage is the '
                         'held-out E13.5, so these are exactly the genes whose '
                         'non-linearity has to be predicted at a test timepoint.')
    ap.add_argument('--all_genes', action='store_true',
                    help='keep every qualifying event instead of --per_block')
    args = ap.parse_args()
    if args.all_genes:
        args.per_block = 10 ** 9
    sfx = ('_rev' if args.mode == 'reversal_last' else '') + \
          ('_all' if args.all_genes else '')

    z = np.load(f'{C.OUT}/pseudobulk_real_{args.window}.npz', allow_pickle=True)
    mean, rep, frac = z['mean'], z['rep'], z['frac']
    genes = z['genes'].astype(str)
    cts = z['cell_types'].astype(str)
    stages = z['stages'].astype(str)
    K, T, G = mean.shape
    if T < 3:
        raise SystemExit('need >= 3 stages for an interior extremum')

    qval = np.vstack([bh(anova_p(rep[k])[0]) for k in range(K)])
    expressed = frac.max(1) >= FRAC_MIN

    rows = []
    for k in range(K):
        ok = np.flatnonzero((qval[k] < FDR) & expressed[k])
        P = mean[k][:, ok]                     # [T, n]
        R = rep[k][:, :, ok]                   # [T, Rep, n]
        for sign, name in ((+1, 'peak'), (-1, 'dip')):
            S = sign * P
            col = np.arange(S.shape[1])
            if args.mode == 'reversal_last':
                # extremum pinned to the second-to-last stage; the run up to it must be
                # monotone (no decrease at any step) and the last step must reverse.
                istar = np.full(S.shape[1], T - 2)
                monotone = np.all(np.diff(S[:T - 1], axis=0) >= -1e-9, axis=0)
                rise = S[T - 2, col] - S[0, col]
                fall = S[T - 2, col] - S[T - 1, col]
                extra = monotone
            else:
                interior = S[1:T - 1]
                istar = interior.argmax(0) + 1
                rise = S[istar, col] - S[0, col]
                fall = S[istar, col] - S[T - 1, col]
                extra = np.ones(S.shape[1], bool)
            amp = np.minimum(rise, fall)
            # every pseudo-replicate must show the same ordering
            SR = sign * R
            repok = np.all(SR[istar, :, col] >
                           np.maximum(SR[0, :, col], SR[T - 1, :, col]), axis=1)
            sel = np.flatnonzero((amp >= args.delta) & repok & extra)
            for j in sel:
                rows.append(dict(gene=genes[ok[j]], gi=int(ok[j]),
                                 cell_type=cts[k], ki=k, direction=name,
                                 istar=int(istar[j]), peak_stage=stages[istar[j]],
                                 amp=float(amp[j]), rise=float(rise[j]),
                                 fall=float(fall[j]), qval=float(qval[k, ok[j]])))

    ev = pd.DataFrame(rows)
    if ev.empty:
        raise SystemExit('no non-monotone events found; lower --delta')
    print(f'{len(ev)} raw events over {ev.gene.nunique()} genes')
    print(ev.groupby(['direction', 'peak_stage']).size().to_string())

    # one event per (gene, direction): keep its strongest cell type
    ev = ev.sort_values('amp', ascending=False).drop_duplicates(['gene', 'direction'])
    keep = []
    for (d, s), grp in ev.groupby(['direction', 'peak_stage']):
        keep.append(grp.nlargest(args.per_block, 'amp'))
    ev = pd.concat(keep)
    # block order: peaks by stage, then dips by stage
    order = {f'{d}@{s}': (0 if d == 'peak' else 1) * 100 + i
             for i, s in enumerate(stages) for d in ('peak', 'dip')}
    ev['block'] = ev.direction + '@' + ev.peak_stage
    ev = ev.sort_values(['block', 'amp'], key=lambda c: c.map(order) if c.name == 'block'
                        else -c)
    ev.to_csv(f'{C.OUT}/events_nonmono_{args.window}{sfx}.csv', index=False)
    np.savez_compressed(f'{C.OUT}/layout_nonmono_{args.window}{sfx}.npz',
                        gene_index=ev.gi.values.astype(int),
                        ct_index=ev.ki.values.astype(int),
                        gene=ev.gene.values.astype(str),
                        cell_type=ev.cell_type.values.astype(str),
                        block=ev.block.values.astype(str),
                        direction=ev.direction.values.astype(str),
                        istar=ev.istar.values.astype(int),
                        amp=ev.amp.values, stages=stages, cell_types=cts)
    print(f'\nkept {len(ev)} events -> layout_nonmono_{args.window}{sfx}.npz')
    print(ev.groupby('block', sort=False).size().to_string())


if __name__ == '__main__':
    main()
