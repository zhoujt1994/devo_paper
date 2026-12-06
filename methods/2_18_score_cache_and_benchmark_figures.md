<!-- nav -->
[Contents](README.md) | Previous: [Steering toward a specified fate (Task 7)](2_17_steering.md) | Next: [Component ablation](2_19_ablation.md)
# Score cache and benchmark figures

**Results section:** Devo iterates and steers cell-state transitions across embryogenesis  
**Paragraph of the main text:** "We trained Devo on mouse, zebrafish, and human embryos ..."; "The methods diverged when each was applied repeatedly to its own predictions ..."; "Beyond expression changes within cell types, development requires cells to move between cell types ..."  
**Figures:** 2B, 2C, 2F, S2A to S2D, S4A to S4E

The benchmark figures compare all methods on all seven tasks. They read one table collection, the score cache, which holds one row per data point of one metric of one model. This page builds the cache from the score tables of the earlier pages and draws the figures. The inputs are the tables of [Expression change (Tasks 1 and 2)](2_06_expression_change_scores.md) (step 5), [Cell-type specificity and non-linear dynamics](2_14_celltype_specificity_scores.md) (step 3), [Cell-type transitions](2_15_celltype_transitions.md) (steps 1 to 3) and [Steering](2_17_steering.md) (step 5), and the generated cells of the [text-to-cell generators](2_11_baselines_text_generators.md). Steps 1 to 3 prepare inputs of the cache, step 4 builds it, and steps 5 to 7 draw Figures 2B and 2C, Figure 2F, and Figures S2 and S4.

## Step 1. Store the tables of Tasks 3 to 7 per model

The scorers of Tasks 3 to 7 each write one table for all models. `--split` copies every (model, pair) block of seven tables (the table of Tasks 3 and 4, the four one-step tables of Tasks 5 and 6, the two tables of Task 7) into one file per model, in the layout of Tasks 1 and 2. `--collect` rebuilds each table as the concatenation of its files and refuses a rebuild that would lose a model. No score is computed. The rollout tables of Tasks 5 and 6 are used as written. Always run `--split` before `--collect` after a scoring step. The launcher `run_t56.sh` of the transition tasks ends with these two calls; repeat them when a table of Tasks 3, 4 or 7 changed afterwards.

```bash
python pipeline/embryo/scoring/t56/store_shared_tables.py --split
python pipeline/embryo/scoring/t56/store_shared_tables.py --collect
```

- **Inputs and outputs:** the seven tables under `$DEVO_PAPER_WORK/embryo/scores/{t34,t56,t7}/`; `$DEVO_PAPER_WORK/embryo/scores/store/<task>/<pair>/<model>.csv`
- **Scripts:** [`pipeline/embryo/scoring/t56/store_shared_tables.py`](../pipeline/embryo/scoring/t56/store_shared_tables.py)

## Step 2. Score the text-to-cell generators

C2S (zero-shot) and InstructCell receive a prompt with a cell type and a day and emit cells. They have no source cell, so rollout, cell-type transitions and steering from one source are not defined for them, and there are no zebrafish generations. The script scores their cells with the definitions of the other methods: Task 1 (mouse, one-step, 6 held-out stages), Tasks 3 and 4 (the E13.5 column of the real pseudobulk table is replaced by the generated cells) and Task 7 (classification, marker correlation and pairwise score of the cells generated for each of the 9 fates at E8.5a). The generated matrices are first renormalised to log1p of counts per 10,000. A cell type with fewer than 3 generated cells is filled with zeros in Task 1 and is not scored in the other tasks.

```bash
python pipeline/embryo/scoring/cache/score_textgen_tasks.py
```

- **Inputs:** `$DEVO_PAPER_WORK/baselines/predictions/textgen/{c2s_zeroshot/generated_mouse_zeroshot.h5ad,instructcell/generated_mouse_instructcell.h5ad}` (step 4 of [Text-to-cell generators](2_11_baselines_text_generators.md)); the processed mouse stage files; `scores/ref/degs/`; `scores/t34/pseudobulk_real_late.npz`
- **Outputs:** `$DEVO_PAPER_WORK/embryo/scores/textgen/textgen_{t1,t3b,t6}.csv`, `textgen_t6_pairwise.csv`
- **Scripts:** [`pipeline/embryo/scoring/cache/score_textgen_tasks.py`](../pipeline/embryo/scoring/cache/score_textgen_tasks.py), [`pipeline/embryo/scoring/t7/steer_zself.py`](../pipeline/embryo/scoring/t7/steer_zself.py)
- **Resources:** 4 CPUs, 43 s, peak memory 16.0 GB

## Step 3. Copy the Task 3 and 4 rows of CellFlow and STATE per model

The cache builder reads the Task 3 and 4 values of a CellFlow or STATE model from a file of its own. The script copies the row of each model from the complete table into such a file. It computes nothing. `--with_balanced` includes the three STATE models `state_expr_nc_tgt_bal{,_s1,_s2}`, which are the STATE row of the figures.

```bash
python pipeline/embryo/scoring/cache/fan_out_t34.py --with_balanced
```

- **Inputs:** `$DEVO_PAPER_WORK/embryo/scores/t34/laststep_onestep_anova.csv`
- **Outputs:** `$DEVO_PAPER_WORK/embryo/scores/t34/per_arm/<model>/laststep_onestep_anova.csv` (18 files)
- **Scripts:** [`pipeline/embryo/scoring/cache/fan_out_t34.py`](../pipeline/embryo/scoring/cache/fan_out_t34.py)

## Step 4. Build the table of the comparison methods and the score cache

`build_model_cache.py` writes one file per (model, task group); the groups are `g1_T1T5` (mouse: Tasks 1 and 5), `g2_T2T6` (zebrafish: Tasks 2 and 6), `g3_T3T4` and `g4_T7`. A data point is one (target stage, cell type) for the per-cell-type metrics of Tasks 1 and 2, one target stage for their population metrics, one stage pair for Tasks 5 and 6, one specified fate or fate pair for Task 7, and one value per seed for Tasks 3 and 4. For a Devo bar the three training seeds are averaged within each data point; a (target, cell type) needs at least 30 generated cells in a seed to count (`score_parts.py`).

For the comparison methods the builder calls `make_baseline_pertask.py`. Per task it chooses the construction that stands for a method. For a method with two constructions, the per-cell-type metrics read the construction that works per cell type and the 16 population metrics read the population construction; the table at the top of that script lists the prediction tags. CellFlow and STATE are read over their three seeds, and the text generators from the tables of step 2. Every value that `baseline_spec.py` declares undefined for a method is removed, for example the rollout columns of a method without a rollout. A metric that a model cannot have is absent from the cache; it is never 0.

```bash
python pipeline/embryo/scoring/cache/build_model_cache.py
# steps 3 and 4, and step 1 of the ablation page, in one call:
STAGES=cache bash pipeline/embryo/scoring/run_eval.sh
```

- **Inputs:** `$DEVO_PAPER_WORK/embryo/scores/store/{T1,T1roll,T2,T2roll}/` and `scores/t12/`; `scores/t34/` with the copies of step 3; `scores/t56/`; `scores/t7/`; `scores/textgen/`
- **Outputs:** `$DEVO_PAPER_WORK/embryo/scores/hoct_baselines_pertask_table.csv`; `$DEVO_PAPER_WORK/embryo/scores/model_cache/<group>/<model>.csv` and `INDEX.csv` (columns `model, category, mode, task, metric, column, key, point, value, resolution`; copy in `source_data/embryo/model_cache/`)
- **Scripts:** [`pipeline/embryo/scoring/cache/build_model_cache.py`](../pipeline/embryo/scoring/cache/build_model_cache.py), [`pipeline/embryo/scoring/cache/make_baseline_pertask.py`](../pipeline/embryo/scoring/cache/make_baseline_pertask.py), [`pipeline/embryo/scoring/cache/score_parts.py`](../pipeline/embryo/scoring/cache/score_parts.py), [`pipeline/embryo/scoring/cache/baseline_spec.py`](../pipeline/embryo/scoring/cache/baseline_spec.py), [`pipeline/embryo/scoring/hoct_manifest.py`](../pipeline/embryo/scoring/hoct_manifest.py), [`pipeline/embryo/scoring/run_eval.sh`](../pipeline/embryo/scoring/run_eval.sh)
- **Resources:** 1 CPU, less than 2 min, less than 2 GB

## Step 5. Draw Figures 2B and 2C

Four axes in one file. The two left axes are Figure 2B: one-step prediction from real cells of the preceding stage, ten methods. The two right axes are Figure 2C: rollout, four methods (rollout is defined only for methods that can take their own output as input). In each pair, the first axis is the Pearson correlation between the predicted and the real change within cell types, and the second is the same correlation for the mean of the whole population. Bars are means over data points, error bars are the s.e.m., and dots are drawn when a bar has at most 10 data points. The mouse (Task 1) and zebrafish (Task 2) data points are pooled in one bar. Values of Devo, STATE and CellFlow are means over three training seeds within each data point. C2S and InstructCell have mouse data points only.

![Figures 2B and 2C](img/Figure2/fig2bc_bar_pooled_species.png)

```bash
python code/embryo/plot_fig2bc_bar.py                    # pooled species, the version in the figure
python code/embryo/plot_fig2bc_bar.py --species mouse    # mouse stages only (not in the paper)
```

- **Inputs:** `source_data/embryo/model_cache/`: columns `Task1_1step_perCT_delta`, `Task1_1step_pop_delta`, `Task1_Iter_perCT_delta`, `Task1_Iter_pop_delta` of group `g1_T1T5` and the `Task2_` columns of the same names of group `g2_T2T6`; methods `Devo (latent)`, `STATE-expr (rp)`, `CellFlow-gene (rp)`, `[textgen] C2S zero-shot`, `[textgen] InstructCell`, `Linear sc (all traj)`, `1-NN (cell retrieval)`, `Resample`, `Copy`, `Mean (bulk)`
- **Outputs:** `panels/Figure2/fig2bc_bar_pooled_species.pdf` and `.csv` (plotted values with the number of data points per bar)
- **Scripts:** [`code/embryo/plot_fig2bc_bar.py`](../code/embryo/plot_fig2bc_bar.py), [`code/embryo/score_cache.py`](../code/embryo/score_cache.py) (reader of the cache), [`code/embryo/seed_groups.py`](../code/embryo/seed_groups.py) (combines the training seeds of a method)

## Step 6. Draw Figure 2F

Two rows (mouse, zebrafish) and four columns, all under rollout, for Devo, STATE, CellFlow and Copy. Columns 1 and 2: the row-wise correlation of the transition matrix with the optimal-transport reference (`row_r`), and the share of source types whose most frequent target type agrees (`top1`). Columns 3 and 4: the same two scores without the transitions that keep the cell type. Bars are means over stage pairs, error bars are the s.e.m., and every stage pair is a dot.

![Figure 2F](img/Figure2/fig2f_ctalign_rollout.png)

```bash
python code/embryo/plot_fig2f_ctalign.py
```

- **Inputs:** `source_data/embryo/model_cache/`: columns `Task5_Iter_{ctmap,offdiag}_{row_r,top1}` (group `g1_T1T5`) and `Task6_Iter_{ctmap,offdiag}_{row_r,top1}` (group `g2_T2T6`)
- **Outputs:** `panels/Figure2/fig2f_ctalign_rollout.pdf`
- **Scripts:** [`code/embryo/plot_fig2f_ctalign.py`](../code/embryo/plot_fig2f_ctalign.py), [`code/embryo/score_cache.py`](../code/embryo/score_cache.py), [`code/embryo/seed_groups.py`](../code/embryo/seed_groups.py)

## Step 7. Draw Figures S2 and S4

One script draws both figures into one file. Figure S2 is the two upper blocks: Task 1 in mouse (S2A one-step, S2B rollout; 8 metrics each) and Task 2 in zebrafish (S2C, S2D). Figure S4 is the five lower blocks: Task 3 (S4A, 4 metrics), Task 4 (S4B, 2 metrics), Task 5 (S4C; upper row one-step, lower row rollout), Task 6 (S4D) and Task 7 (S4E, 3 metrics). The blocks were separated and the panel letters were added by hand.

Each small axis is one metric with 16 methods: Devo, STATE (expression and embedding output), CellFlow (gene, PCA and VAE space), C2S zero-shot, InstructCell, Linear sc, Linear bulk, Linear bulk sc, 1-NN, 1-NN cell, Copy, Resample and Mean. A bar is the mean over the data points of the metric, and the error bar is the s.e.m. A bar with 2 to 10 data points also shows the data points as dots. A method without a value for a metric has no bar. The number in a panel title is the score of real target cells for that metric (row `Data ceiling` of the cache), where it exists. An error bar or a bar that leaves the axis range is cut and marked with a triangle; the script prints the values of the cut bars. The axis of "steer pairwise" starts at 0.5, the value expected by chance.

![Figures S2 and S4](img/FigureS2/figS2_S4_benchmark_all_metrics.png)

```bash
python code/embryo/plot_figS2_S4_benchmark.py
```

- **Inputs:** `source_data/embryo/model_cache/` (all groups)
- **Outputs:** `panels/FigureS2/figS2_S4_benchmark_all_metrics.pdf` and `.csv` (mean, s.e.m. and number of data points of every bar)
- **Scripts:** [`code/embryo/plot_figS2_S4_benchmark.py`](../code/embryo/plot_figS2_S4_benchmark.py), [`code/embryo/benchmark_tasks.py`](../code/embryo/benchmark_tasks.py) (tasks and metrics in drawing order), [`code/embryo/score_cache.py`](../code/embryo/score_cache.py), [`code/embryo/seed_groups.py`](../code/embryo/seed_groups.py)

## Notes

- The horizontal jitter of the dots in step 7 uses a fixed random seed.
- The cache also holds the models of the [component ablation](2_19_ablation.md). The ablation figures are drawn from the score tables directly, not from the cache.
<!-- nav -->
[Contents](README.md) | Previous: [Steering toward a specified fate (Task 7)](2_17_steering.md) | Next: [Component ablation](2_19_ablation.md)
