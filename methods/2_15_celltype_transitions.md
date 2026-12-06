<!-- nav -->
[Contents](README.md) | Previous: [Molecular programs: cell-type specificity and non-linear dynamics (Tasks 3 and 4)](2_14_celltype_specificity_scores.md) | Next: [Attribution of predicted fates to the genes of the source cell](2_16_fate_attribution.md)
# Cell-type transitions (Tasks 5 and 6) and transition diagrams

**Results section:** Devo iterates and steers cell-state transitions across embryogenesis  
**Paragraph of the main text:** "Beyond expression changes within cell types, development requires cells to move between cell types ..."  
**Figures:** 2G, S5 (2F, S4C and S4D are drawn in [Score cache and benchmark figures](2_18_score_cache_and_benchmark_figures.md))

Development moves cells between cell types. Tasks 5 (mouse) and 6 (zebrafish) compare the cell-type transitions that each method generates with the optimal-transport coupling between real cells of consecutive stages. For every held-out stage pair, a method gives a matrix of source cell type by target cell type, and the reference is the same matrix of the training trajectories ([Embryo atlases: optimal-transport trajectories](2_02_embryo_ot_trajectories.md), step 2). Step 1 scores the one-step predictions and step 2 the rollout predictions. Step 3 repeats both scores without the transitions that keep the cell type. Steps 4 and 5 reduce the mouse rollout tables to the runs of the transition diagram and draw it (Figures 2G and S5). The predictions come from [Benchmark inference](2_05_embryo_benchmark_inference.md) (step 2), and the cell type labels of the generated cells come from step 3 of [Expression change (Tasks 1 and 2)](2_06_expression_change_scores.md). All steps run on CPU and do not import the Devo package.

## Step 1. Build the transition matrices and score them, one-step

For each held-out stage pair of a species (6 in mouse, 5 in zebrafish), the script builds the reference matrix `OT`: the crosstab of source and target cell type over the trajectories of the zarr store. For each model it builds the crosstab of the real cell type of the source cell (row i of the evaluation zarr store) and the cell type assigned to generated cell i. The assigned type is the majority of the 15 nearest real target cells in the PCA space of the target stage; the label is read from the label cache when the scorer of Tasks 1 and 2 stored it, and is computed and stored otherwise. Both axes span all annotated cell types of the stage. `row_r` is the mean over source types of the Pearson r between the row-normalised model row and the reference row, clipped at 0 and weighted by the reference mass of the row; a row that the model left empty scores 0. `top1` is the weighted share of rows with the same most frequent target type. `cov_mass` and `r_on_cov` split `row_r` (`row_r = cov_mass * r_on_cov`). The list of models comes from the registry (`manifest.py --ctmap_extra`). Rows that are already in the table are kept when the prediction file is unchanged; `CTMAP_FORCE=1` recomputes them.

```bash
S=pipeline/embryo/scoring
CTMAP_EXTRA="$(python $S/manifest.py --ctmap_extra T5)" python $S/t56/compute_ct_transition.py mouse
CTMAP_EXTRA="$(python $S/manifest.py --ctmap_extra T6)" python $S/t56/compute_ct_transition.py zebrafish
# steps 1 to 3 in one call (it ends with the store step of the score cache page):
bash pipeline/embryo/scoring/t56/run_t56.sh
```

- **Inputs:** `$DEVO_PAPER_WORK/embryo/zarr/devo_{mouse,zebrafish}_ot_alltime_data.zarr`; `$DEVO_PAPER_WORK/embryo/scores/ref/test_zarrs/<pair>_unknown.zarr`; `$DEVO_PAPER_WORK/embryo/pred_all/pred_<tag>_<target>_unknown.npy` (and `srcct_<tag>_<target>_unknown.npy` for a method that records the source cell type of its rows); `scores/ref/ct_pca_cache/`; `scores/ct_label_cache/`; the processed stage files
- **Outputs:** `$DEVO_PAPER_WORK/embryo/scores/t56/ct_matrices_{mouse,zebrafish}.npz` (keys `<pair>|OT`, `<pair>|labels_src`, `<pair>|labels_tgt`, `<pair>|<model>`), `ct_alignment_{mouse,zebrafish}.csv`
- **Scripts:** [`pipeline/embryo/scoring/t56/compute_ct_transition.py`](../pipeline/embryo/scoring/t56/compute_ct_transition.py), [`pipeline/embryo/scoring/t56/run_t56.sh`](../pipeline/embryo/scoring/t56/run_t56.sh), [`pipeline/embryo/scoring/manifest.py`](../pipeline/embryo/scoring/manifest.py)
- **Resources:** 8 CPUs; all passes of steps 1 to 3 for 9 models from stored labels: 3.8 min and 9.0 GB; with new labels for 6 models: 18 min and 14.1 GB

## Step 2. Build the transition matrices and score them, rollout

The same script with `CTMAP_GENSRC=1 CTMAP_OUT_SUFFIX=_rollout`. The rows of the model matrix are now the cell types assigned to the model's own generated cells at the source stage, joined by row index with the generated cells at the target stage. These source labels are only read from the label cache; a (model, pair) without stored source labels is skipped with a message. Only chained predictions are scored: tags that contain `rollout`, and `copyroll` (the cells of the first stage carried to every later stage; alias `copy_rollout`). Both variables are needed, because `CTMAP_GENSRC=1` alone would write into the one-step table.

```bash
S=pipeline/embryo/scoring
CTMAP_GENSRC=1 CTMAP_OUT_SUFFIX=_rollout CTMAP_EXTRA="$(python $S/manifest.py --ctmap_extra T5 --rollout)" \
  python $S/t56/compute_ct_transition.py mouse
CTMAP_GENSRC=1 CTMAP_OUT_SUFFIX=_rollout CTMAP_EXTRA="$(python $S/manifest.py --ctmap_extra T6 --rollout)" \
  python $S/t56/compute_ct_transition.py zebrafish
```

- **Inputs:** as step 1, with the rollout predictions `pred_<tag>_rollout_<stage>_unknown.npy`; the labels that the rollout scoring of Tasks 1 and 2 stored
- **Outputs:** `$DEVO_PAPER_WORK/embryo/scores/t56/ct_matrices_rollout_{mouse,zebrafish}.npz`, `ct_alignment_rollout_{mouse,zebrafish}.csv`
- **Scripts:** [`pipeline/embryo/scoring/t56/compute_ct_transition.py`](../pipeline/embryo/scoring/t56/compute_ct_transition.py)

## Step 3. Score the transitions that change the cell type

Over one step most cells keep their cell type, so a method that copies its input scores well in steps 1 and 2. `offdiag_ct_alignment.py` reads the matrices of both steps and, for each source cell type, removes the column of the same cell type from the model row and from the reference row before scoring. Rows are weighted by the off-diagonal reference mass, an empty model row scores 0, and the Pearson r is clipped at 0. A row needs at least 4 remaining target types and a pair at least 4 scored rows; this removes mouse E4.5 to E5.25 and zebrafish hpf4.3 to hpf4.8.

```bash
python pipeline/embryo/scoring/t56/offdiag_ct_alignment.py
CTMAP_OUT_SUFFIX=_rollout python pipeline/embryo/scoring/t56/offdiag_ct_alignment.py
```

- **Inputs:** `$DEVO_PAPER_WORK/embryo/scores/t56/ct_matrices{,_rollout}_{mouse,zebrafish}.npz`
- **Outputs:** `$DEVO_PAPER_WORK/embryo/scores/t56/ct_alignment_offdiag{,_rollout}_{mouse,zebrafish}.csv` (`od_row_r`, `od_top1`, `od_cov_mass`, `od_r_on_cov`, `n_rows`, `n_covered`)
- **Scripts:** [`pipeline/embryo/scoring/t56/offdiag_ct_alignment.py`](../pipeline/embryo/scoring/t56/offdiag_ct_alignment.py)
- **Resources:** CPU, seconds

## Step 4. Reduce the mouse rollout tables to the runs of the diagram

The script keeps, from the mouse rollout tables of steps 2 and 3, the 10 runs of the diagram (three seeds each of Devo, STATE and CellFlow, and `copy_rollout`), the reference matrices and the axis labels. It drops the centroid arrays and the column with file fingerprints. No value changes.

```bash
python pipeline/embryo/scoring/t56/reduce_fig2g_tables.py
```

- **Inputs:** `$DEVO_PAPER_WORK/embryo/scores/t56/ct_matrices_rollout_mouse.npz`, `ct_alignment_rollout_mouse.csv`, `ct_alignment_offdiag_rollout_mouse.csv`
- **Outputs:** `$DEVO_PAPER_WORK/embryo/scores/t56/fig2g/ct_matrices_rollout_mouse_fig2g.npz`, `ct_alignment_rollout_mouse_fig2g.csv`, `ct_alignment_offdiag_rollout_mouse_fig2g.csv` (copies in `source_data/embryo/`)
- **Scripts:** [`pipeline/embryo/scoring/t56/reduce_fig2g_tables.py`](../pipeline/embryo/scoring/t56/reduce_fig2g_tables.py)

## Step 5. Draw the transition diagram (Figures 2G and S5)

Five held-out mouse stage pairs (rows: E6.5 to E6.75, E7.5 to E7.75, E8.0 to E8.25, E8.25 to E8.5a, E12.5 to E13.5) by five columns (reference, Devo, STATE, CellFlow, Copy), all under rollout. Every column has the same left blocks: the 12 most abundant source cell types of the reference at their proportions among these 12. A ribbon is that proportion times the method's P(target type | source type). The white block collects the target types outside the 12 drawn ones. A hatched source block means that the method generated no cell of that type. The matrices of Devo, STATE and CellFlow are means over three seeds. The two numbers above a panel are `row_r` and `od_row_r`. Figure 2G of the paper is the row E12.5 to E13.5 of this diagram with the columns of the reference, Devo and STATE. Figure S5 is the complete diagram at a smaller panel size, drawn by the same script with the argument `compact`; it is not shown a second time here.

![Figure 2G and Figure S5](img/Figure2/fig2g_sankey_rollout.png)

```bash
python code/embryo/plot_ct_sankey.py            # Figure 2G
python code/embryo/plot_ct_sankey.py compact    # Figure S5
```

- **Inputs:** `source_data/embryo/ct_matrices_rollout_mouse_fig2g.npz`, `ct_alignment_rollout_mouse_fig2g.csv`, `ct_alignment_offdiag_rollout_mouse_fig2g.csv`
- **Outputs:** `panels/Figure2/fig2g_sankey_rollout.pdf`; `panels/FigureS5/figS5_sankey_rollout_compact.pdf`
- **Scripts:** [`code/embryo/plot_ct_sankey.py`](../code/embryo/plot_ct_sankey.py)

## Notes

- The rollout tables of step 2 have no row for the mouse pair E4.5 to E5.25: there is no cell-type reference for E4.5, so no labels of the generated source cells of this pair are stored.
- Do not run two copies of step 1 or 2 at the same time: every pass reads its table, adds rows and writes it back.
- `CTMAP_ONLY="substr1,substr2"` restricts the launcher `run_t56.sh` to the models whose names contain one of the substrings.
<!-- nav -->
[Contents](README.md) | Previous: [Molecular programs: cell-type specificity and non-linear dynamics (Tasks 3 and 4)](2_14_celltype_specificity_scores.md) | Next: [Attribution of predicted fates to the genes of the source cell](2_16_fate_attribution.md)
