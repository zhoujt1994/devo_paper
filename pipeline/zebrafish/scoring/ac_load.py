"""Module of step 3 of methods/4b_03_zebrafish_heldout_combinations.md (imported by aggregate_v3.py): the two constants of the aggregation rule of the embryo benchmark.

  MIN_NGEN  a (target, cell type) row of the common scorer is kept only if at least this number of generated cells was
            assigned to the cell type; cell types below it are dropped, not set to zero
  PERCT     the metrics that are scored within cell types (group by [target, cell_type], mean, then average); all other
            metrics are per (model, target) already
The values are those of the loader that the other parts of the project use for the same scorer output; its loading
functions for other experiments are not included.

Inputs:  none
Outputs: none
"""
MIN_NGEN = 30
PERCT = {"pearson", "cosine_sim", "r2", "delta_pearson", "fc_pearson",
         "deg_auroc", "deg_aupr", "delta_pearson_gensrc", "fc_pearson_gensrc",
         "marker_gene_corr", "marker_ct_corr"}
