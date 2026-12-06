<!-- nav -->
[Contents](README.md) | Previous: [Zebrafish knockout atlas: training and predictions of Devo, STATE and CellFlow](4b_02_zebrafish_training_and_predictions.md) | Next: [Zebrafish knockout atlas: later stages predicted from early stages](4b_04_zebrafish_later_stages.md)
# Zebrafish knockout atlas: scores, and the held-out knockout x stage combinations

**Results section:** Devo predicts how genetic knockouts alter zebrafish development  
**Paragraph of the main text:** "We first held out 15 knockout × stage combinations ..."  
**Figures:** 4E, S11B, S11C, S11D

The first test of the benchmark holds out 15 knockout x stage combinations (held-out set H1) and predicts each of them from
control cells at 18 hpf (test `2_H1xS2`, 14 targets) or from control cells of the target stage (test `1_H1xS1`, 15
targets). Most of the change from the 18-hpf cells is normal development, so two scores isolate the part that belongs to the
knockout: the knockout effect and the deviation from the average trajectory of the other knockouts. This page computes all
scores of the benchmark, for every test, from the predictions and manifests of
[Zebrafish knockout atlas: training and predictions of Devo, STATE and CellFlow](4b_02_zebrafish_training_and_predictions.md)
(steps 6 to 9). Steps 1 to 5 run the common scorer, add the energy distance and the trajectory deviation, and average
over training seeds. Step 6 computes the knockout effect and step 7 the distance to the source cells. Steps 8 to 11 draw the
panels of the first test. The next three pages draw their panels from the same tables.

## Step 1. Fit a cell-type classifier for every target

For each measured target condition, the script fits a multinomial logistic regression (C = 1, at most 500 iterations) on
the 56 control components of at most 50,000 cells of that condition (seed 0). The labels are the cell types
`cell_type_broad` of the atlas. Step 2, and the abundance table of
[Zebrafish knockout atlas: tissue defects of the knockouts](4b_05_zebrafish_tissue_defects.md), use the classifier to assign a
cell type to generated cells. The list of 86 conditions holds every target of the test table and its embryo half `#B`.

```bash
python pipeline/zebrafish/scoring/build_ct_cache_lr.py $(cat pipeline/zebrafish/configs/ct_lr_cache_conditions.txt)
```

- **Inputs:** `W/embedding/ctrl_pca.joblib`, `W/data/zscape_1925_lognorm.h5ad`, [`configs/ct_lr_cache_conditions.txt`](../pipeline/zebrafish/configs/ct_lr_cache_conditions.txt)
- **Outputs:** `W/embedding/ct_lr_cache/zscape_<condition>.joblib` (86 files)
- **Scripts:** [`pipeline/zebrafish/scoring/build_ct_cache_lr.py`](../pipeline/zebrafish/scoring/build_ct_cache_lr.py)
- **Resources:** 4 CPU, 24 GB, about 1 min per condition

## Step 2. Score every prediction of a test

The script reads all manifests of one test. Part 1 calls the common scorer once per target and source, with every prediction
of that pair. The scorer is the scorer of the embryo benchmark with three additions: a condition id takes the place of a
stage (`--species zscape`), the classifier of step 1 assigns the cell types, and predictions with values above 20 are not
converted from counts. Generated expression is not floored at zero. Part 2 adds four scores per prediction. The one that the
figures use is `edist_ctrlpca`: the energy distance (squared Euclidean) between the generated cells and at most 2,500
measured target cells in the 56 control components. The others are `r_perp`, `cf_ct_acc` and `ct_lfc_r`.

```bash
for t in 1_H1xS1 2_H1xS2 3_H2xS1 3_H2strictxS1 4_H3xS3 5_H3xS2 6_H4xS3 7_H4xS2; do
  python pipeline/zebrafish/scoring/score_v3.py $t
done
```

- **Inputs:** `W/predictions_v3/`, `W/baselines/manifests_v3/<test>.txt`, `W/models/manifests/<test>__*.txt`, `W/embedding/{ctrl_pca.joblib, X_ctrlpca.npy, ct_lr_cache/}`, `W/splits/v3/`
- **Outputs:** `W/scores_v3/ac/<test>.csv` (one row per prediction, target and cell type), `W/scores_v3/extra/<test>.csv` (one row per prediction and target)
- **Scripts:** [`pipeline/zebrafish/scoring/score_v3.py`](../pipeline/zebrafish/scoring/score_v3.py), [`pipeline/zebrafish/scoring/analyze_comprehensive_zscape.py`](../pipeline/zebrafish/scoring/analyze_comprehensive_zscape.py); modules of the embryo part that the scorer imports: [`eval_paths.py`](../pipeline/embryo/scoring/eval_paths.py), [`stages.py`](../pipeline/embryo/inference/stages.py), [`ct_label_cache.py`](../pipeline/embryo/scoring/t12/ct_label_cache.py). The columns are defined in [`analyze_comprehensive.py`](../pipeline/embryo/scoring/t12/analyze_comprehensive.py) of the embryo part.
- **Resources:** 4 CPU, 20 GB, 9 to 37 min per test

## Step 3. Aggregate the scores per target

The script averages the scores of step 2 over draws and cell types with the rule of the embryo benchmark. A cell type
counts when at least 30 generated cells were assigned to it (`MIN_NGEN` in `ac_load.py`). Scores within cell types are
averaged per target and cell type and then over cell types. Population scores and the scores of part 2 are averaged per
target.

```bash
python pipeline/zebrafish/scoring/aggregate_v3.py
```

- **Inputs:** `W/scores_v3/ac/<test>.csv`, `W/scores_v3/extra/<test>.csv` (step 2), `W/splits/v3/tests.csv`
- **Outputs:** `W/scores_v3/per_target.csv`, `summary.csv`, `summary.md`
- **Scripts:** [`pipeline/zebrafish/scoring/aggregate_v3.py`](../pipeline/zebrafish/scoring/aggregate_v3.py), [`pipeline/zebrafish/scoring/ac_load.py`](../pipeline/zebrafish/scoring/ac_load.py)

## Step 4. Score the deviation from the average trajectory

For a held-out condition that is predicted from a source, the average trajectory is the change from the source to the
plate-matched control cells of the target stage, plus the mean effect of the training knockouts at that stage (each against
its own plate-matched control). This is the variant `avg_other_plate`; the script also writes three other variants. The
measured deviation is the measured change from the source minus the average trajectory, and the predicted deviation is the
predicted change minus the same average. The 50 genes with the largest absolute measured deviation are chosen on embryo half A.
The predicted deviation is compared with the measured deviation of half B on these genes (Pearson r, R²). A prediction that
reproduces only the average trajectory scores 0. The script covers the six tests of H1, H3 and H4.

```bash
python pipeline/zebrafish/scoring/traj_dev.py
```

- **Inputs:** `W/predictions_v3/` and the manifests, `W/splits/v3/`, `W/data/zscape_1925_lognorm.h5ad`
- **Outputs:** `W/scores_v3/traj_dev.csv`, `traj_dev_summary.csv`
- **Scripts:** [`pipeline/zebrafish/scoring/traj_dev.py`](../pipeline/zebrafish/scoring/traj_dev.py)
- **Resources:** 4 CPU, 20 GB, about 5 min

## Step 5. Average over training seeds

The script joins the tables of steps 3 and 4 and groups the three training seeds of each model into one family (`lat_sc`,
`lat_sc_roll`, `lat_ft`, `state`, `cellflow` and so on). The table per target holds the mean over seeds. A reference
prediction has one value, the mean of its 3 draws. The script also writes means and standard deviations over seeds and
paired comparisons between the models.

```bash
python pipeline/zebrafish/scoring/seed_tables.py
```

- **Inputs:** `W/scores_v3/per_target.csv` (step 3), `W/scores_v3/traj_dev.csv` (step 4), `W/splits/v3/tests.csv`
- **Outputs:** `W/scores_v3/seed_per_target.csv` (stored as `source_data/zebrafish/seed_per_target.csv`; columns used by the figures: `edist_ctrlpca`, `traj_avg_other_plate`), `seed_summary.csv`, `seed_paired.csv`, `seed_summary.md`
- **Scripts:** [`pipeline/zebrafish/scoring/seed_tables.py`](../pipeline/zebrafish/scoring/seed_tables.py)

## Step 6. Score the knockout effect

The knockout effect is the mean expression of the cells minus the mean expression of the plate-matched control cells of the
target stage. The 50 genes with the largest absolute measured effect are chosen on embryo half A. The predicted effect is
compared with the measured effect of half B on these genes: `deg50_r` is the Pearson r and `deg50_r2` the R². The family
`ceiling` uses half A as the prediction. The second script averages over the training seeds with the convention of step 5.

```bash
for t in 1_H1xS1 2_H1xS2 3_H2xS1 3_H2strictxS1 4_H3xS3 5_H3xS2 6_H4xS3 7_H4xS2; do
  python pipeline/zebrafish/scoring/ko_deg.py $t
done
python pipeline/zebrafish/scoring/ko_deg_tables.py
```

- **Inputs:** `W/predictions_v3/` and the manifests, `W/data/zscape_1925_lognorm.h5ad`
- **Outputs:** `W/scores_v3/ko_deg/<test>.csv`; `W/scores_v3/ko_deg_per_target.csv` (stored as `source_data/zebrafish/ko_deg_per_target.csv`), `ko_deg_summary.csv`, `ko_deg_paired.csv`
- **Scripts:** [`pipeline/zebrafish/scoring/ko_deg.py`](../pipeline/zebrafish/scoring/ko_deg.py), [`pipeline/zebrafish/scoring/ko_deg_tables.py`](../pipeline/zebrafish/scoring/ko_deg_tables.py)
- **Resources:** 4 CPU, 16 GB, 40 s per test

## Step 7. Compute the energy distance to the source cells

The script computes the energy distance of step 2 between each prediction and at most 2,500 source cells, for the two
tests that start from 18-hpf control cells. The row `measured` is the distance between the measured target cells and the
source cells.

```bash
python pipeline/zebrafish/scoring/edist_source.py 2_H1xS2 7_H4xS2
```

- **Inputs:** `W/predictions_v3/` and the manifests, `W/embedding/{ctrl_pca.joblib, X_ctrlpca.npy}`
- **Outputs:** `W/scores_v3/edist_source.csv` (stored as `source_data/zebrafish/edist_source.csv`)
- **Scripts:** [`pipeline/zebrafish/scoring/edist_source.py`](../pipeline/zebrafish/scoring/edist_source.py)
- **Resources:** 4 CPU, 16 GB, about 5 min

## Step 8. Draw Figure 4E (left)

The panel shows the Pearson correlation between the predicted and the measured deviation from the average trajectory
(column `traj_avg_other_plate`) for the held-out combinations that are predicted from 2,500 control cells at 18 hpf (test
`2_H1xS2`, n = 14). Bars show the mean and error bars the s.e.m. over combinations; single dots are drawn when n is at most 10. P values are from two-sided Wilcoxon
signed-rank tests of STATE and of CellFlow against Devo, paired by combination.

![Figure 4E, left](img/Figure4/fig4e_left_trajectory_deviation.png)

```bash
python code/zebrafish/plot_fig4ef_knockout_effect.py trajdev
```

- **Inputs:** `source_data/zebrafish/seed_per_target.csv` (step 5)
- **Outputs:** `panels/Figure4/fig4e_left_trajectory_deviation.pdf` and `.csv`
- **Scripts:** [`code/zebrafish/plot_fig4ef_knockout_effect.py`](../code/zebrafish/plot_fig4ef_knockout_effect.py)

## Step 9. Draw Figure 4E (right) and Figure S11D

The file has two axes with the Pearson correlation between the predicted and the measured knockout effect (column
`deg50_r`). The right axes are Figure 4E, right: the combinations predicted from control cells at 18 hpf (test `2_H1xS2`,
n = 14). The left axes are Figure S11D: the same combinations predicted from control cells of the target stage (test
`1_H1xS1`, n = 15), so that no developmental interval is generated. Bars, error bars and tests are those of step 8.

![Figure 4E, right, and Figure S11D](img/Figure4/fig4e_right_figS11d_knockout_effect.png)

```bash
python code/zebrafish/plot_fig4ef_knockout_effect.py koeffect
```

- **Inputs:** `source_data/zebrafish/ko_deg_per_target.csv` (step 6)
- **Outputs:** `panels/Figure4/fig4e_right_figS11d_knockout_effect.pdf` and `.csv`
- **Scripts:** [`code/zebrafish/plot_fig4ef_knockout_effect.py`](../code/zebrafish/plot_fig4ef_knockout_effect.py)

## Step 10. Draw Figure S11B

The left axes show the energy distance between generated and measured cells (column `edist_ctrlpca`) for test `2_H1xS2`
(n = 14). The right axes of the file show the energy distance to the 18-hpf source cells.

![Figure S11B](img/FigureS11/figS11b_edist.png)

```bash
python code/zebrafish/plot_figS11.py b
```

- **Inputs:** `source_data/zebrafish/seed_per_target.csv` (step 5), `source_data/zebrafish/edist_source.csv` (step 7)
- **Outputs:** `panels/FigureS11/figS11b_edist.pdf` and `.csv`
- **Scripts:** [`code/zebrafish/plot_figS11.py`](../code/zebrafish/plot_figS11.py)

## Step 11. Draw Figure S11C

The panel compares the knockout effect of Devo with rollout through the intermediate stages (`lat_sc_roll`) with the
single-step prediction (`lat_sc`) for test `2_H1xS2`. Each dot is one combination.

![Figure S11C](img/FigureS11/figS11c_rollout.png)

```bash
python code/zebrafish/plot_figS11.py c
```

- **Inputs:** `source_data/zebrafish/ko_deg_per_target.csv` (step 6)
- **Outputs:** `panels/FigureS11/figS11c_rollout.pdf` and `.csv`
- **Scripts:** [`code/zebrafish/plot_figS11.py`](../code/zebrafish/plot_figS11.py)

## Notes

- The classifier fit of step 1 (lbfgs) and the nearest-neighbour search of step 2 (pynndescent) are not bitwise repeatable.
  Small differences in the cell-type columns are expected between two runs. The energy distance, the knockout effect and the
  trajectory deviation do not depend on them.
<!-- nav -->
[Contents](README.md) | Previous: [Zebrafish knockout atlas: training and predictions of Devo, STATE and CellFlow](4b_02_zebrafish_training_and_predictions.md) | Next: [Zebrafish knockout atlas: later stages predicted from early stages](4b_04_zebrafish_later_stages.md)
