#!/usr/bin/env python
"""Figure S12D: measured and predicted change in expression for the top genes of two knockouts at 36 hpf.

For each knockout (tbx16+msgn1 and cdx4+cdx1a at 36 hpf, test 7_H4xS2), the genes are taken from the 50 genes of the
knockout-effect score (largest absolute effect on one half of the embryos): the 10 most decreased and the 10 most increased
by the measured effect over all embryos. Columns: measured effect, then the predicted effect of Devo, STATE and CellFlow
(mean over prediction tags, that is, over training seeds). The effect is the difference from plate-matched control embryos.
The color limit of each heat map is its largest absolute value. Rows carry zebrafish gene names.

Input   source_data/zebrafish/ct_comp_7_H4xS2_deg.csv   one row per (target, prediction tag, gene); `effF` = measured effect
                                                        over all embryos (rows `measured_B`), `eff` = predicted effect
        source_data/zebrafish/gene_map_1925.csv         zebrafish symbols of each human-symbol gene of the panel
Output  panels/FigureS12/figS12d_degs.pdf and .csv
"""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from zs_common import DATA, FAM, fam_of, save

GM = pd.read_csv(DATA / 'gene_map_1925.csv')


def zf_name(h):
    """Zebrafish symbol(s) of one human-symbol column. Unnamed loci (zgc:, si:, LOC, ENSDARG, im:, wu:) are dropped when a
    named symbol exists; paralogs that differ in the last letter are merged (acta1a + acta1b -> acta1a/b)."""
    z = sorted(set(GM[GM.human == h].zf_symbol.dropna().astype(str)))
    nmd = [x for x in z if not x.startswith(('zgc:', 'si:', 'LOC', 'ENSDARG', 'im:', 'wu:'))] or z
    if not nmd:
        return h.lower()
    if len(nmd) > 1 and len({x[:-1] for x in nmd}) == 1:
        return nmd[0][:-1] + '/'.join(x[-1] for x in nmd)
    return nmd[0] if len(nmd) == 1 else '/'.join(nmd[:2]) + ('+' if len(nmd) > 2 else '')


def main():
    D = pd.read_csv(DATA / 'ct_comp_7_H4xS2_deg.csv')
    D['fam'] = D.tag.map(fam_of)
    fig, axs = plt.subplots(1, 2, figsize=(3.9, 3.6))
    tables = []
    for ax, t in zip(axs, ['tbx16+msgn1@36', 'cdx4+cdx1a@36']):
        d = D[D.target == t]
        m = d[d.tag == 'measured_B'].set_index('gene')
        e = m.effF.sort_values()
        print(t, 'of the 50 genes:', int((e < 0).sum()), 'decreased,', int((e > 0).sum()), 'increased')
        genes = list(e.index[:10]) + list(e[e > 0].index[-10:])
        cols = {'Measured': m.loc[genes, 'effF']}
        for f in ['lat_sc', 'state', 'cellflow']:
            cols[FAM[f]] = d[d.fam == f].groupby('gene').eff.mean().loc[genes]
        H = pd.DataFrame(cols)
        v = np.nanmax(np.abs(H.values))
        im = ax.imshow(H.values, cmap='RdBu_r', vmin=-v, vmax=v, aspect='auto', rasterized=True)
        ax.axhline(9.5, lw=0.8, color='k')
        ax.set_xticks(range(H.shape[1]))
        ax.set_xticklabels(H.columns, rotation=90)
        ax.set_yticks(range(len(H)))
        ax.set_yticklabels([zf_name(g) for g in H.index], fontsize=7.5, fontstyle='italic')
        ax.set_title(t.replace('@', ' ') + ' hpf', fontsize=8.5, fontstyle='italic')
        ax.spines[:].set_visible(True)
        cb = fig.colorbar(im, ax=ax, fraction=0.06, pad=0.04)
        cb.set_ticks([-v, v])
        cb.set_ticklabels([f'{-v:.1f}', f'{v:.1f}'])
        cb.ax.tick_params(labelsize=7)
        tables.append(H.assign(target=t, zebrafish=[zf_name(g) for g in H.index]).reset_index())
    fig.tight_layout()
    save(fig, 'FigureS12', 'figS12d_degs', pd.concat(tables))


if __name__ == '__main__':
    main()
