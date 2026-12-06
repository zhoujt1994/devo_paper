#!/usr/bin/env python
"""Scores of Tasks 1 and 2 for the two bulk baselines, mean and nearest condition (step 4 of methods/2_06_expression_change_scores.md).

    python score_bulk_baselines.py <species> <ct_tag> <pop_tag> <label> <tgt:src> [<tgt:src> ...] <out_csv>
    python score_bulk_baselines.py mouse mean_bulk_ct_hoct mean_bulk_pop_hoct mean_bulk E13.5:E12.5 out.csv

These baselines predict one profile per cell type and one profile of the whole population; they have no cells, so no cell
type is assigned. They are scored against the real mean profiles:
    per cell type : predicted profile against the real mean profile of the type at the target stage; the change is taken
                    against the real mean profile of the type at the source stage. Cell types with at least 10 real target
                    cells are scored; a type that the baseline does not supply has no row; a type absent from the source
                    stage has the profile values and NaN for the change values.
    population    : predicted population profile against the real mean over all cells.
The formulas (log2 fold change, mean profiles, temporal genes) are imported from analyze_comprehensive.py. The csv has the
columns of that scorer that apply, so scores_store.py --split reads it. proportion_corr and ct_coverage are NaN: a bulk
method predicts no composition.

Inputs:  eval_paths.PRED_ALL/pred_<ct_tag>_<target>_unknown.npz (profiles, cell_types) and pred_<pop_tag>_<target>_unknown.npy
         (written by pipeline/baselines/); processed atlas of the two stages; eval_paths.DEGS.
Outputs: <out_csv>.
"""
import os, sys
import numpy as np, pandas as pd
from scipy.stats import pearsonr

from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import eval_paths as P                      # noqa: E402
import analyze_comprehensive as AC          # noqa: E402  formulas and loaders of the real data

PRED = str(P.PRED_ALL)


def score(species, ct_tag, pop_tag, label, pairs, out_csv):
    rows = []
    for pr in pairs:
        tgt, src = pr.split(":")
        f_ct = f"{PRED}/pred_{ct_tag}_{tgt}_unknown.npz"
        f_pop = f"{PRED}/pred_{pop_tag}_{tgt}_unknown.npy"
        if not (os.path.exists(f_ct) and os.path.exists(f_pop)):
            print(f"  MISSING {tgt}: {os.path.basename(f_ct)} / {os.path.basename(f_pop)}")
            continue
        z = np.load(f_ct, allow_pickle=True)
        prof, cts = z["profiles"], list(z["cell_types"])
        pred_pop = np.load(f_pop)

        true_X, true_ct, _ = AC.load_real(tgt, species)
        cond_X, cond_ct, _ = AC.load_real(src, species)
        true_ct = np.char.lower(np.asarray(true_ct, dtype=str))
        cond_ct = np.char.lower(np.asarray(cond_ct, dtype=str))
        valid = [c for c in np.unique(true_ct) if (true_ct == c).sum() >= 10]
        pb_true = AC.pseudobulk(true_X, true_ct, valid)
        pb_cond = AC.pseudobulk(cond_X, cond_ct, valid)
        degs = AC.load_cached_degs(src, tgt)
        if degs is None:
            degs = AC.top_temporal_degs(cond_X, true_X)

        # population: one number per (model, target), repeated on every row like the cell scorer
        dg_p, dr_p = pred_pop[degs] - cond_X.mean(0)[degs], true_X.mean(0)[degs] - cond_X.mean(0)[degs]
        dpop = float(pearsonr(dg_p, dr_p)[0])
        fpop = float(pearsonr(AC._fc(pred_pop[degs], cond_X.mean(0)[degs]),
                              AC._fc(true_X.mean(0)[degs], cond_X.mean(0)[degs]))[0])

        for c in valid:
            if c not in cts or c not in pb_true:
                continue                      # a type the baseline cannot supply has no row
            # A type absent from the source stage keeps its profile values (they need no source); only the change
            # values are NaN for it, as in analyze_comprehensive.py.
            _has_src = c in pb_cond
            g = prof[cts.index(c)]
            t = pb_true[c]
            cd = pb_cond[c] if _has_src else None
            dg = dr = None
            if _has_src:
                dg, dr = g[degs] - cd[degs], t[degs] - cd[degs]
            rows.append(dict(
                model=label, target=tgt, source=src, cell_type=c,
                n_gen=int((true_ct == c).sum()), n_real=int((true_ct == c).sum()),
                pearson=float(pearsonr(g, t)[0]),
                r2=float(AC.r2_score(t, g)),
                # NaN when the type is absent from the source: there is no change to predict.
                delta_pearson=(float(pearsonr(dg, dr)[0]) if _has_src else float('nan')),
                fc_pearson=(float(pearsonr(AC._fc(g[degs], cd[degs]),
                                           AC._fc(t[degs], cd[degs]))[0]) if _has_src else float('nan')),
                delta_pearson_pop=dpop, fc_pearson_pop=fpop,
                # a bulk method predicts no cell-type distribution
                proportion_corr=float('nan'), ct_coverage=float('nan'),
                ct_coverage_ratio=float('nan')))
        print(f"  {label} {tgt}: {len([r for r in rows if r['target']==tgt])} cell types", flush=True)
    if not rows:
        sys.exit("no rows scored")
    pd.DataFrame(rows).to_csv(out_csv, index=False)
    print(f"wrote {out_csv} ({len(rows)} rows)")


if __name__ == "__main__":
    sp, ct_tag, pop_tag, label = sys.argv[1:5]
    pairs = sys.argv[5:-1]
    score(sp, ct_tag, pop_tag, label, pairs, sys.argv[-1])
