<!-- nav -->
[Contents](README.md) | Previous: [Score cache and benchmark figures](2_18_score_cache_and_benchmark_figures.md) | Next: [Organoids and disease: data and software](3_00_data_and_software.md)
# Component ablation

**Results section:** Devo iterates and steers cell-state transitions across embryogenesis  
**Paragraph of the main text:** "To test the design choices described above, we performed ablations ..."  
**Figures:** S7A to S7D, S8A to S8E

The ablation retrains the embryo model with one component of the architecture or of the training procedure removed or replaced at a time, and scores each variant on all seven tasks. The variants are the arms of step 1 of [Embryo model: training](2_04_embryo_training.md), three seeds each; the table of that step names the setting that each arm changes. Each arm is sampled and scored with the same steps as the deployed model: [Benchmark inference](2_05_embryo_benchmark_inference.md) (step 1), [Expression change (Tasks 1 and 2)](2_06_expression_change_scores.md) (steps 3 and 5), [Cell-type specificity and non-linear dynamics](2_14_celltype_specificity_scores.md) (steps 2 and 3), [Cell-type transitions](2_15_celltype_transitions.md) (steps 1 to 3) and [Steering](2_17_steering.md) (steps 3 and 5). A model is always sampled with the tables and settings of its training; the registry holds them per arm. Step 1 of this page copies the rows of the ablation models from the complete score tables. Step 2 draws Figures S7 and S8, which one script writes into one file.

## Step 1. Copy the score rows of the ablation models

Figures S7 and S8 read the score tables directly. The script copies, from each complete table, the rows of the 54 ablation models (18 bars with 3 seeds each; `hoct_manifest.bars("dep")`) and writes the list of the bars to `ablation_arms.json`: label, changed components, and the name of each seed's model in each score table. No value is changed. The bar "ZINB output mean" is the arm `zinb_ctrl_fx` sampled a second time with `DEVO_ZINB_EMIT=mean` (models `v2u_hoct_zinb_ctrl_fx_s<seed>_emean` of the registry).

```bash
python pipeline/embryo/scoring/cache/make_ablation_scores.py
```

- **Inputs:** `$DEVO_PAPER_WORK/embryo/scores/t12/ev_*.csv`; `scores/t34/laststep_onestep_anova.csv`; `scores/t56/ct_alignment*.csv`; `scores/t7/{fidelity,pairwise}_metrics_noclip.csv`
- **Outputs:** `$DEVO_PAPER_WORK/embryo/scores/ablation_scores/` (copy in `source_data/embryo/ablation_scores/`):

| file | content | used for |
|---|---|---|
| `ablation_arms.json` | the 18 bars | bar order, design matrix |
| `ev_mouse_<stage>.csv`, `ev_zebra_<stage>.csv` | one-step scores, one row per (model, cell type) of a held-out stage | Tasks 1 and 2, one-step |
| `ev_mouseroll_<stage>.csv`, `ev_zebraroll_<stage>.csv` | the same for rollout (model names end with `_rollout`) | Tasks 1 and 2, rollout |
| `laststep_onestep_anova.csv` | one row per model | Tasks 3 and 4 |
| `ct_alignment[_offdiag][_rollout]_{mouse,zebrafish}.csv` | one row per (model, stage pair) | Tasks 5 and 6 |
| `fidelity_metrics_noclip.csv`, `pairwise_metrics_noclip.csv` | one row per (model, source, specified fate) or fate pair | Task 7 |

- **Scripts:** [`pipeline/embryo/scoring/cache/make_ablation_scores.py`](../pipeline/embryo/scoring/cache/make_ablation_scores.py), [`pipeline/embryo/scoring/hoct_manifest.py`](../pipeline/embryo/scoring/hoct_manifest.py)

## Step 2. Draw Figures S7 and S8

One axis per metric with 18 bars. Figure S7 is the two upper blocks of the file: Task 1 in mouse (S7A one-step, S7B rollout) and Task 2 in zebrafish (S7C, S7D). Figure S8 is the five lower blocks: Task 3 (S8A), Task 4 (S8B), Task 5 (S8C), Task 6 (S8D) and Task 7 (S8E). The blocks were separated and the panel letters were added by hand. The matrix below the bars shows which components differ from the reference model in each bar.

A bar is the mean over the data points, and the error bar is the s.e.m. A bar with 2 to 10 data points also shows the data points as dots. The dashed line is the mean of the reference model (arm `ctrl`); the blue bar is the deployed model. Seeds are averaged within each data point. Data points: held-out stages for the population, proportion and coverage metrics; (held-out stage, cell type) pairs for the per-cell-type and profile metrics, where a cell type counts only if the model generated at least 30 cells of it, so the number of pairs differs between models; the three seeds for Tasks 3 and 4; stage pairs for Tasks 5 and 6; specified fates or fate pairs for Task 7. A panel whose lowest bar is below -1 is cut at -1, and the cut bar is marked with a triangle. The three models that were trained with dropout of the stage text and of u are scored in the conditioning mode in which they are used (u only for mouse, stage text only for zebrafish).

Bar order: reference model, reported model (latent space), stage and u dropout, dropout + source dropout, source dropout (labeled), no stage text, stage one-hot, species one-hot, cell-type label one-hot, no u, no delta-u, no moment loss, legacy source conditioning, scheduled sampling, ZINB loss, ZINB output mean, diffusion, no OT coupling.

![Figures S7 and S8](img/FigureS7/figS7_S8_ablation.png)

```bash
python code/embryo/plot_figS7_S8_ablation.py
```

- **Inputs:** `source_data/embryo/ablation_scores/`
- **Outputs:** `panels/FigureS7/figS7_S8_ablation.pdf` and `.csv` (mean, s.e.m. and number of data points of every bar)
- **Scripts:** [`code/embryo/plot_figS7_S8_ablation.py`](../code/embryo/plot_figS7_S8_ablation.py), [`code/embryo/benchmark_tasks.py`](../code/embryo/benchmark_tasks.py)

## Notes

- The plotting script stops with an error if a bar has fewer data points than expected for a metric with a fixed number of data points (held-out stages, seeds, stage pairs, fates).
- The steering inference reads the vector of a specified fate from the table of cell type labels that the model was trained with. For the arm with one-hot cell type labels this is the one-hot table (step 3 of [Steering](2_17_steering.md)).
<!-- nav -->
[Contents](README.md) | Previous: [Score cache and benchmark figures](2_18_score_cache_and_benchmark_figures.md) | Next: [Organoids and disease: data and software](3_00_data_and_software.md)
