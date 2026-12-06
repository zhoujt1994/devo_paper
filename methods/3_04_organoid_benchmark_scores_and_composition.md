<!-- nav -->
[Contents](README.md) | Previous: [Organoid benchmark: Copy, Linear, STATE and CellFlow](3_03_organoid_benchmark_comparison_methods.md) | Next: [Glioblastoma organoids: prediction from diseased starting cells](3_05_glioblastoma_organoids.md)
# Organoid benchmark: scores, accuracy panels and cell-type composition

**Results section:** Development and its diversion by disease in human organoids  
**Paragraph of the main text:** "To evaluate prediction in organoids, we used two published integrated atlases of human organoids ..."; "Devo also reproduced the sequence of compositional changes during culture ..."  
**Figures:** 3A, 3B, S9B, S9C

This page scores the predictions of the benchmark and draws its panels. The question is how well each method predicts the
change in expression of a held-out study, one-step and under iteration, and whether the Devo rollout follows the change in
cell-type composition during culture. The inputs are the predictions of
[Devo](3_02_organoid_benchmark_devo.md) (steps 3 and 4) and of the
[comparison methods](3_03_organoid_benchmark_comparison_methods.md) (steps 2, 5 and 6). Steps 1 and 2 apply the scorer of the
embryo benchmark to every model and held-out study. Step 3 chooses the checkpoint of each trained model and writes the
paired tests. Steps 4 to 6 draw the accuracy panels (Figure 3A, S9B, S9C). Step 7 draws the cell-type composition of one
held-out brain study (Figure 3B) from the same score tables.

## Step 1. Build the cell-type assignment caches of the organoid study-days

The scorer assigns a cell type to each generated cell by a vote of its 15 nearest real cells. This step prepares that
search for every day of every held-out study with the cache builder of the embryo benchmark
(`build_pca_cache.py organoid <study>_d<day>`): z-score, PCA (at most 100 components), choice of the significant components,
and a 15-nearest-neighbor index on all real cells of the day (`DEVO_ORG_REAL_BASIS=all`). A day with fewer than 60 cells or
with one cell type gets no cache (days 9, 11 and 12 of `brain_fle`); the scorer then assigns cell types by nearest neighbors
in gene space.

```bash
bash pipeline/organoid_disease/scoring/build_org_pca.sh            # default: the 20 held-out studies; or: build_org_pca.sh <study> ...
```

- **Inputs:** atlas files of step 1 of [organoid atlases and trajectories](3_01_organoid_atlases_and_trajectories.md)
- **Outputs:** `$DEVO_PAPER_WORK/embryo/scores/ref/ct_pca_cache/organoid_<study>_d<day>.joblib` (the cache folder of the embryo
  scorer; 109 files for the 112 study-days)
- **Scripts:** [`pipeline/organoid_disease/scoring/build_org_pca.sh`](../pipeline/organoid_disease/scoring/build_org_pca.sh);
  [`pipeline/embryo/scoring/build_pca_cache.py`](../pipeline/embryo/scoring/build_pca_cache.py) of the embryo section
- **Resources:** 8 CPUs; 1 to 20 min and 4 to 45 GB per study-day.

## Step 2. Score every model on every held-out study

For one held-out study and one mode (`onestep` or `rollout`), every model with predictions is scored with the scorer of the
embryo benchmark: `analyze_comprehensive.py --species organoid --pair <study>_d<target>:<study>_d<previous day> --cond_mode
unknown`, one call per target day. The per-day tables are concatenated. The script sets `DEVO_NO_CLIP_GEN=1` and
`DEVO_ORG_REAL_BASIS=all` for the scorer. With `--species organoid` the scorer reads the real cells through
`modules/organoid_common.py`. The cell-type vote, the gene set (top 50 genes by absolute rank-sum statistic) and the gates on
the number of source cells are those of Figure 2. The first target of a rollout has no generated source, so its `*_gensrc`
values are empty. The tables are then copied to `source_data/`.

```bash
for S in $(PYTHONPATH=code/organoid_disease python -c "import organoid_folds as F; print(' '.join(F.STUDIES))"); do
  for M in onestep rollout; do python pipeline/organoid_disease/scoring/fig3_ac_score.py $S $M; done
done
for M in onestep rollout; do
  cp $DEVO_PAPER_WORK/organoid_disease/fold/fold_ac/scores_$M/[a-z]*.csv source_data/organoid_disease/fold_scores/scores_$M/
done
```

- **Inputs:** all predictions in `$DEVO_PAPER_WORK/organoid_disease/fold/preds/`; caches of step 1; atlas files
- **Outputs:** `$DEVO_PAPER_WORK/organoid_disease/fold/fold_ac/scores_<mode>/<study>.csv` (one row per model, target day and
  cell type; the per-day tables are `_<study>_d<t>.csv`); copies in `source_data/organoid_disease/fold_scores/scores_<mode>/`
- **Scripts:** [`pipeline/organoid_disease/scoring/fig3_ac_score.py`](../pipeline/organoid_disease/scoring/fig3_ac_score.py);
  [`pipeline/embryo/scoring/t12/analyze_comprehensive.py`](../pipeline/embryo/scoring/t12/analyze_comprehensive.py) of the
  embryo section
- **Resources:** 4 CPUs; 3 to 11 min and 32 to 34 GB per study and mode (72 models).

## Step 3. Choose the checkpoint of each trained model and write the paired tests

`fold_summary.py` defines the data points. Per cell type: a (study, target day, cell type) with at least 30 generated cells.
Population: a (study, target day). The training seeds are averaged inside a data point. One-step uses the columns
`delta_pearson` and `delta_pearson_pop`; rollout uses `delta_pearson_gensrc` and `delta_pearson_pop_gensrc` (the predicted
change is taken against the preceding output of the model). The value of a study is the mean of its data points.
`fold_grid.py` applies the checkpoint rule to each trained model. For each of the four measures it takes the checkpoint with
the highest mean over the 20 studies; a checkpoint is within range if its mean paired difference to that best checkpoint is
at most one paired standard error; the earliest checkpoint within range is the choice of the measure. The model uses the
checkpoint that most measures choose (a tie goes to the later one): Devo step 32,000, STATE step 24,000, CellFlow iteration
90,000. Both scripts write two-sided Wilcoxon signed-rank tests on paired study values.

```bash
python code/organoid_disease/fold_grid.py
cp panels/FigureS9/fold_grid_studylevel.csv source_data/organoid_disease/fold_grid_studylevel.csv
python code/organoid_disease/fold_summary.py
```

- **Inputs:** `source_data/organoid_disease/fold_scores/scores_{onestep,rollout}/<study>.csv`
- **Outputs:** `panels/FigureS9/fold_grid_steps.csv` (mean per checkpoint and measure), `fold_grid_studylevel.csv` (chosen
  checkpoint of each model and training regime, with mean, s.e.m. and n), `fold_grid_tests.csv` (tests between training
  regimes and between methods); `panels/Figure3/fold_summary.csv`, `fold_summary_paired.csv`, `fold_summary_studylevel.csv`
  (Devo against each other method)
- **Scripts:** [`code/organoid_disease/fold_grid.py`](../code/organoid_disease/fold_grid.py),
  [`code/organoid_disease/fold_summary.py`](../code/organoid_disease/fold_summary.py),
  [`code/organoid_disease/organoid_folds.py`](../code/organoid_disease/organoid_folds.py)

## Step 4. Draw Figure 3A

Figure 3A shows the accuracy on the 20 held-out studies in four axes: one-step and iterative prediction, with the change in
expression scored within cell types (per-CT) or over all cells (population). Each bar is the mean of the 20 study values and
the error bar is the s.e.m. over studies. Methods: Devo, STATE and CellFlow trained from random initialization (at the
checkpoints of step 3), Linear (one-step axes only) and Copy. The iterative population value of Copy is 0 by definition (a
flat predicted change). The script also writes `fig3a_fold_benchmark.csv` with n, mean, s.e.m. and every study value of each
bar.

![Figure 3A](img/Figure3/fig3a_fold_benchmark.png)

```bash
python code/organoid_disease/plot_fig3a_fold.py
```

- **Inputs:** `source_data/organoid_disease/fold_scores/`, `source_data/organoid_disease/fold_grid_studylevel.csv`
- **Outputs:** `panels/Figure3/fig3a_fold_benchmark.pdf`, `fig3a_fold_benchmark.csv`
- **Scripts:** [`code/organoid_disease/plot_fig3a_fold.py`](../code/organoid_disease/plot_fig3a_fold.py), with `fold_summary.py`

## Step 5. Draw Figure S9B

Figure S9B shows the axes of Figure 3A separately for the 13 brain studies (upper row) and the 7 intestine, lung and pancreas
studies (lower row). Dots (studies) are drawn only where a bar has at most 10 studies, which is the lower row.

![Figure S9B](img/FigureS9/figS9b_fold_split.png)

```bash
python code/organoid_disease/plot_fig3a_fold.py split
```

- **Inputs:** as step 4
- **Outputs:** `panels/FigureS9/figS9b_fold_split.pdf`, `figS9b_fold_split.csv`
- **Scripts:** [`code/organoid_disease/plot_fig3a_fold.py`](../code/organoid_disease/plot_fig3a_fold.py)

## Step 6. Draw Figure S9C

Figure S9C shows the four axes of Figure 3A for two training regimes of Devo, STATE and CellFlow: trained on organoids from
random initialization (dark bars) and the embryo model without organoid training (zero-shot, light bars), with Linear
(one-step axes only) and Copy. Bar = mean of the 20 study values, error bar = s.e.m. over studies; the script asserts n = 20
for every bar.

![Figure S9C](img/FigureS9/figS9c_fold_regimes.png)

```bash
python code/organoid_disease/plot_figS9c_fold_regimes.py
python code/organoid_disease/plot_figS9c_fold_regimes.py with_finetune    # not a panel: adds the models initialized from the embryo model
```

- **Inputs:** as step 4
- **Outputs:** `panels/FigureS9/figS9c_fold_regimes.pdf`, `.csv`; the second command writes `figS9c_fold_regimes_with_finetune.pdf`, `.csv`
- **Scripts:** [`code/organoid_disease/plot_figS9c_fold_regimes.py`](../code/organoid_disease/plot_figS9c_fold_regimes.py)

## Step 7. Draw Figure 3B

Figure 3B shows stacked bars of the cell-type fractions of the Uzquiano brain organoid study (`brain_uzq`, held out in fold 2)
at its 12 target days (35 to 192), for the real cells and for the Devo rollout that starts from the first measured day (day
23). The counts come from the score tables: `n_real` is the number of real cells of the cell type at the target day, and
`n_gen` is the number of generated cells that the scorer assigned to the cell type. The fractions of Devo are means over the
three training seeds. The script also writes the same plot for all 20 studies (real, one-step, iterative), every fraction,
and the agreement per study and day (Pearson r over cell types and total variation distance) for Devo, STATE and CellFlow.

![Figure 3B](img/Figure3/fig3b_fold_composition.png)

```bash
python code/organoid_disease/plot_fig3b_fold_prop.py
```

- **Inputs:** `source_data/organoid_disease/fold_scores/scores_{onestep,rollout}/<study>.csv` (columns `model`, `target`,
  `cell_type`, `n_real`, `n_gen`)
- **Outputs:** `panels/Figure3/fig3b_fold_composition.pdf`, `fig3b_fold_composition_all20.pdf`, `fig3b_fold_composition.csv`,
  `fig3b_fold_composition_agreement.csv`
- **Scripts:** [`code/organoid_disease/plot_fig3b_fold_prop.py`](../code/organoid_disease/plot_fig3b_fold_prop.py)

## Notes

- The score tables in `source_data/organoid_disease/fold_scores/` also hold rows of models whose training and inference are
  not part of this repository: organoid models initialized from the embryo models (`dA_f5lf_*`, `f5stft*`, `f5cfft*`) and
  the zero-shot Devo variant with the stage text embedding (`dA_f5zt_*`). `fold_grid.py` and the option `with_finetune` of
  step 6 read the rows of the models initialized from the embryo models. The scorer of step 2 scores every model whose
  predictions are present, and the rows of one model do not depend on the other models.
- Panel titles, axis labels and keys of the assembled figure were edited by hand after export (for example "1-step pop" for
  "1-step population"). The key of Figure 3B lists the cell types with edited names. The data marks are those of the scripts.
<!-- nav -->
[Contents](README.md) | Previous: [Organoid benchmark: Copy, Linear, STATE and CellFlow](3_03_organoid_benchmark_comparison_methods.md) | Next: [Glioblastoma organoids: prediction from diseased starting cells](3_05_glioblastoma_organoids.md)
