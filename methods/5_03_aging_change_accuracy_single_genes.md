<!-- nav -->
[Contents](README.md) | Previous: [Mouse brain aging: training, rollout and choice of the pairing rule](5_02_aging_training_rollout_pairing_rule.md) | Next: [Mouse brain aging: effect of the microenvironment and its attribution](5_04_aging_microenvironment_attribution.md)
# Mouse brain aging: accuracy of the predicted change and single genes

**Results section:** Devo predicts region-dependent aging of the mouse brain  
**Paragraph of the main text:** "We first scored the change in expression from the start section to the final section ..."; "Single genes showed where the models differ ..."  
**Figures:** 5B, 5C, 5D, 5E, 5F, 5G, S14A, S14B, S14C, S14D

This page asks how accurately the rollouts predict aging: the change from the start section to the final section, the course of
single genes over the ages of a long rollout, and the spatial maps of age genes. The inputs are the rollouts of Devo spatial and
Devo no spatial trained on the `ot50` pairs and the age genes (steps 2 and 3 of
[training, rollout and choice of the pairing rule](5_02_aging_training_rollout_pairing_rule.md)). Steps 1 to 4 compute the
tables: the scores of the two models, the comparison method Linear sc, the tables of accuracy and trajectories, and the accuracy
of the maps. Steps 5 to 9 draw Figures 5B to 5G and S14. The wrapper `bash pipeline/aging/scoring/aging_4_tables.sh` runs
steps 1 to 4 together with the table steps of the other pages of this section.

## Step 1. Score the rollouts of the two models of Figure 5

The same script as in step 4 of [training, rollout and choice of the pairing rule](5_02_aging_training_rollout_pairing_rule.md)
is called for Devo spatial and Devo no spatial on the `ot50` pairs. Per rollout and group, it computes the Pearson r over genes
between the predicted and the real change from the start section, for all 300 genes and for the 50 age genes. The rows of the
linear regression are taken from the first model. The call writes `aging_gene_groups.csv` again, now with two models; the
later steps read this version.

```bash
DEVO_AG_ARMS=aging_h5ct_latent_sp_ot50,aging_h5ct_latent_nosp_ot50 python pipeline/aging/scoring/136_aging_gene_rescore.py
```

- **Inputs:** `$DEVO_PAPER_WORK/aging/results/aging_rollout_h5ct/aging_h5ct_latent_{sp,nosp}_ot50/niche_means.pkl`; `$DEVO_PAPER_WORK/aging/datasets/aging_h5ct_fwd/`
- **Outputs:** `$DEVO_PAPER_WORK/aging/results/aging_rollout_h5ct/{age_gene_ranking.csv,aging_gene_groups.csv,aging_gene_summary.csv}` with two models
- **Scripts:** [`pipeline/aging/scoring/136_aging_gene_rescore.py`](../pipeline/aging/scoring/136_aging_gene_rescore.py)

## Step 2. Fit the comparison method Linear sc

Linear sc is linear extrapolation. Per gene, one least-squares slope of expression against age is fitted along the training
pairs of the `ot50` store: beta = sum(da x dx) / sum(da^2). Each cell keeps its own intercept, so a start cell is predicted as
x + beta x (target age minus start age). The method has no microenvironment input. Two fits are made. One fit over all pairs
serves the scores per section and the maps. One fit per cell type serves the scores per group. The predictions are written in the
format of the rollout dumps.

```bash
python pipeline/aging/scoring/prep_linsc_aging.py
```

- **Inputs:** `$DEVO_PAPER_WORK/aging/datasets/aging_h5ct_fwd/{X.npy,meta.json,meta.parquet}`; `$DEVO_PAPER_WORK/aging/datasets/aging_h5ct_ot50/pairs.parquet`; `$DEVO_PAPER_WORK/aging/results/aging_rollout_h5ct/{age_gene_ranking.csv,aging_gene_groups.csv,aging_h5ct_latent_sp_ot50/rollout_dump.pkl}` (step 1)
- **Outputs:** `$DEVO_PAPER_WORK/aging/tables/aging/{linsc_rollout_dump.pkl,linsc_group_dpcc.csv}`
- **Scripts:** [`pipeline/aging/scoring/prep_linsc_aging.py`](../pipeline/aging/scoring/prep_linsc_aging.py)

## Step 3. Write the tables of change accuracy, gene trajectories and age slopes

The script collects Devo spatial, Devo no spatial, Linear sc and the linear regression. It writes the following tables.

| Table | Contents |
|---|---|
| `a_rollout_dpcc.csv`, `b_group_dpcc.csv` | section delta-PCC per rollout and per rollout and group (columns `all`, `age`) |
| `ab_tests.csv` | two-sided Wilcoxon signed-rank tests of Devo spatial against each other model |
| `d_trajectories.csv` | real and predicted group means of the 50 age genes along the two long rollouts; groups with at least 20 cells in every section |
| `e_traj_gene_r.csv` | per rollout, group and age gene: Pearson r over the ages between predicted and real group means |
| `e_traj_group_median_r.csv`, `e_trend_group_median_r.csv` | median of that r over the age genes, per group |
| `f_slope_agreement.csv` | per rollout and group: Pearson r over the age genes between predicted and real slopes against age |
| `ef_tests.csv`, `meta.json` | tests of the trajectory scores; mice, ages, held-out mice, age genes, rollouts |

```bash
python pipeline/aging/scoring/prep_aging_figure.py
```

- **Inputs:** `$DEVO_PAPER_WORK/aging/datasets/aging_h5ct_fwd/`; `$DEVO_PAPER_WORK/aging/results/aging_rollout_h5ct/{age_gene_ranking.csv,aging_gene_groups.csv,aging_h5ct_latent_{sp,nosp}_ot50/rollout_dump.pkl}` (step 1); `$DEVO_PAPER_WORK/aging/tables/aging/linsc_*` (step 2)
- **Outputs:** `$DEVO_PAPER_WORK/aging/tables/aging/` with the tables above (copies in `source_data/aging/`), and `e_residual_check.csv`, `c_maps_57.npz`
- **Scripts:** [`pipeline/aging/scoring/prep_aging_figure.py`](../pipeline/aging/scoring/prep_aging_figure.py)

## Step 4. Score the spatial maps of the age genes

The rollout dumps hold the predicted values of the top 16 age genes for 8,000 start cells. For every age of the two long
rollouts, the script maps the real section of that age into the frame of the start section by inverting the chained
registrations. Predicted values (at the positions of the start cells) and real values (at the mapped positions) are averaged on
a grid of 200 um. The map r is the Pearson r over the grid squares that hold at least 3 cells of each. The cells to draw are
stored (8,000 real cells per section, seed 1).

```bash
python pipeline/aging/scoring/prep_aging_maps.py
```

- **Inputs:** `$DEVO_PAPER_WORK/aging/datasets/aging_h5ct_fwd/{X.npy,xy.npy,meta.json,meta.parquet,registration.csv}`; `$DEVO_PAPER_WORK/aging/results/aging_rollout_h5ct/aging_h5ct_latent_{sp,nosp}_ot50/rollout_dump.pkl`; `$DEVO_PAPER_WORK/aging/tables/aging/linsc_rollout_dump.pkl` (step 2)
- **Outputs:** `$DEVO_PAPER_WORK/aging/tables/aging/{c_spatial_r.csv,c_maps_long.npz}` (copies in `source_data/aging/`)
- **Scripts:** [`pipeline/aging/scoring/prep_aging_maps.py`](../pipeline/aging/scoring/prep_aging_maps.py)

## Step 5. Draw Figures 5B to 5F

One script draws four files. Figures 5B and 5C: violins of the section delta-PCC of each method over the 13 rollouts, over all
300 genes (B) and over the 50 age genes (C).

![Figure 5B and 5C](img/Figure5/fig5bc_rollout_dpcc.png)

Figure 5D: violins of the section delta-PCC on the age genes over 797 values (rollout x group).

![Figure 5D](img/Figure5/fig5d_group_dpcc.png)

Figure 5E: violins of the correlation along the trajectory per group of the two long rollouts (126 groups), median over the 50
age genes.

![Figure 5E](img/Figure5/fig5e_trajectory_pcc.png)

Figure 5F: maps of C4b along the rollout of batch B from the held-out mouse 57, at 18.8, 19.8, 24.6 and 28.5 months; rows Real
and Devo spatial; r is the map r of step 4. The brackets of B to E show stars from the P values in `ab_tests.csv` and
`ef_tests.csv` (* P < 0.05, ** P < 0.01, *** P < 0.001).

![Figure 5F](img/Figure5/fig5f_maps_C4b.png)

```bash
python code/aging/draw_fig5_aging.py
```

- **Inputs:** `source_data/aging/{meta.json,a_rollout_dpcc.csv,ab_tests.csv,b_group_dpcc.csv,e_traj_group_median_r.csv,e_trend_group_median_r.csv,ef_tests.csv}` (step 3); `source_data/aging/{c_maps_long.npz,c_spatial_r.csv}` (step 4)
- **Outputs:** `panels/Figure5/{fig5bc_rollout_dpcc,fig5d_group_dpcc,fig5e_trajectory_pcc,fig5f_maps_C4b}.{svg,pdf,png}`
- **Scripts:** [`code/aging/draw_fig5_aging.py`](../code/aging/draw_fig5_aging.py), [`code/aging/paperstyle.py`](../code/aging/paperstyle.py), [`code/aging/page_style.py`](../code/aging/page_style.py)

## Step 6. Draw Figure 5G

Six axes show the expression of age genes over age in single groups. Columns: C4b in oligodendrocytes of CC/ACO, C4b in
oligodendrocytes of cortex L2/3 (shared y axis), Fcrls in microglia of STR LS/NDB. Rows: the long rollout of batch A (start at
5.4 months) and of batch B (start at 4.3 months). Lines are the predictions of Linear sc, Devo no spatial and Devo spatial.
Symbols are the real group means (open: training mouse, filled: held-out mouse, diamond: start section).

![Figure 5G](img/Figure5/fig5g_monotonic_examples.png)

```bash
python code/aging/draw_fig5g_examples.py
```

- **Inputs:** `source_data/aging/d_trajectories.csv` (step 3)
- **Outputs:** `panels/Figure5/fig5g_monotonic_examples.{pdf,png}`
- **Scripts:** [`code/aging/draw_fig5g_examples.py`](../code/aging/draw_fig5g_examples.py)

## Step 7. Draw Figures S14A and S14D

Each file has two scatter plots with one dot per gene: x is Linear sc (left) or Devo no spatial (right), y is Devo spatial.
Figure S14A: correlation along the trajectory for the 50 age genes, mean over the groups and the two long rollouts.

![Figure S14A](img/FigureS14/figS14a_trajectories.png)

Figure S14D: map r of the 16 mapped age genes, mean over the ages and both long rollouts. The insets give the number of genes
above the diagonal and the P value of a two-sided Wilcoxon signed-rank test over genes. The script computes both and writes them
to two tables.

![Figure S14D](img/FigureS14/figS14d_maps.png)

```bash
python code/aging/draw_figS14_genes.py
```

- **Inputs:** `source_data/aging/e_traj_gene_r.csv` (step 3); `source_data/aging/c_spatial_r.csv` (step 4)
- **Outputs:** `panels/FigureS14/{figS14a_trajectories,figS14d_maps}.{svg,pdf,png}`; `panels/FigureS14/{gene_general_pergene.csv,gene_general_tests.csv}` (copies in `source_data/aging/`, where the column `panel` holds the names `b_aging_trajectories` and `a_aging_maps` for the same rows)
- **Scripts:** [`code/aging/draw_figS14_genes.py`](../code/aging/draw_figS14_genes.py)

## Step 8. Draw Figure S14B

Violins, per method, of the Pearson r over the 50 age genes between the predicted and the real slope of expression against age.
One value is one group of one of the two long rollouts (126 groups). The brackets show stars from the P values in `ef_tests.csv`.

![Figure S14B](img/FigureS14/figS14b_slope_agreement.png)

```bash
python code/aging/draw_figS14_slopes.py
```

- **Inputs:** `source_data/aging/{meta.json,f_slope_agreement.csv,ef_tests.csv}` (step 3)
- **Outputs:** `panels/FigureS14/figS14b_slope_agreement.{svg,pdf,png}`
- **Scripts:** [`code/aging/draw_figS14_slopes.py`](../code/aging/draw_figS14_slopes.py)

## Step 9. Build the table of the held-out ages and draw Figure S14C

`build_heldout_substitution.py` reads `d_trajectories.csv` alone. For every method it computes the mean absolute error between
the predicted and the real group means of the 50 age genes at each held-out age of the two long rollouts (19.8 and 24.6 months
in batch B, 33.2 months in batch A). It also writes a second table, in which the value at every training age is replaced by the
real value before the correlation over ages is computed, and two references that use the real training sections only. Figure
S14C shows the error as bars for Devo spatial, Devo no spatial and Linear sc.

![Figure S14C](img/FigureS14/figS14c_heldout_ages.png)

```bash
python code/aging/build_heldout_substitution.py
python code/aging/draw_figS14c_heldout_ages.py
```

- **Inputs:** `source_data/aging/d_trajectories.csv` (step 3); the drawing script reads `source_data/aging/heldout_substitution_mae.csv`
- **Outputs:** `panels/FigureS14/{heldout_substitution_mae.csv,heldout_substitution_r.csv}`; `panels/FigureS14/figS14c_heldout_ages.{pdf,png}`
- **Scripts:** [`code/aging/build_heldout_substitution.py`](../code/aging/build_heldout_substitution.py), [`code/aging/draw_figS14c_heldout_ages.py`](../code/aging/draw_figS14c_heldout_ages.py)

## Notes

- The three examples of Figure 5G are age genes with a monotonic change (Spearman |rho| with age of at least 0.6 in both long
  rollouts) for which Devo spatial has the lowest mean absolute error at the held-out ages in both rollouts. The groups and
  genes are fixed in `draw_fig5g_examples.py`; no script of this repository performs the selection.
- The linear regression (`LR`) is kept in the tables and tests of step 3. The panels of Figure 5 and Figure S14 do not show it.
<!-- nav -->
[Contents](README.md) | Previous: [Mouse brain aging: training, rollout and choice of the pairing rule](5_02_aging_training_rollout_pairing_rule.md) | Next: [Mouse brain aging: effect of the microenvironment and its attribution](5_04_aging_microenvironment_attribution.md)
