<!-- nav -->
[Contents](README.md) | Previous: [Molecular programs: temporal gene programs and genes that reverse at E12.5](2_13_temporal_gene_programs.md) | Next: [Cell-type transitions (Tasks 5 and 6) and transition diagrams](2_15_celltype_transitions.md)
# Molecular programs: cell-type specificity and non-linear dynamics (Tasks 3 and 4)

**Results section:** Devo iterates and steers cell-state transitions across embryogenesis  
**Paragraph of the main text:** "We next asked whether the generated trajectories reproduce the molecular programs of development ..."  
**Figures:** S4A, S4B (score table; the panels are drawn in [Score cache and benchmark figures](2_18_score_cache_and_benchmark_figures.md))

Tasks 3 and 4 put a number on the question of [Temporal gene programs](2_13_temporal_gene_programs.md) and ask it of every method. All methods predict the held-out stage E13.5 in one step from the same 12,000 real E12.5 cells. Task 3 asks whether the predicted change is placed in the correct cell types. Task 4 asks the same for the genes whose change to E13.5 reverses the preceding trend, which a linear continuation of the trend cannot predict. Step 1 draws the shared seed cells. Step 2 runs every Devo model on them; the comparison methods of the pages 2_07 to 2_11 generate their predictions from the same seed file. Step 3 builds one pseudobulk table per prediction and scores all of them against the real table of step 1 of [Temporal gene programs](2_13_temporal_gene_programs.md).

## Step 1. Draw the seed cells

The script draws 1,000 real E12.5 cells for each of the 12 cell types (generator seed 0) and writes the evaluation zarr store of the step E12.5 to E13.5 with these 12,000 cells in order. It sets `DEVO_EXACT_FRAME0=1`, so that the first frame of the store is this pool itself and not a new random draw from it. It then checks that the 12,000 rows are distinct and that each type has exactly 1,000 rows, and writes one seed file that every later step reads.

```bash
cd pipeline/embryo/inference
PYTHONPATH=$DEVO_PKG python t34_make_seed.py
```

- **Inputs:** `$DEVO_PAPER_WORK/embryo/datasets/mouse_data/seurat_object_{E12.5,E13.5}_processed.h5ad`
- **Outputs:** `$DEVO_PAPER_WORK/embryo/scores/ref/test_zarrs_rollout/rollout_E12.5_to_E13.5_unknown_tde125.zarr`; `$DEVO_PAPER_WORK/embryo/scores/t34/seed_t34_e125_exact.npz` (`python pipeline/embryo/scoring/manifest.py --e125_seed` prints this path)
- **Scripts:** [`pipeline/embryo/inference/t34_make_seed.py`](../pipeline/embryo/inference/t34_make_seed.py), [`pipeline/embryo/inference/run_inference_rollout.py`](../pipeline/embryo/inference/run_inference_rollout.py)
- **Resources:** 1 CPU, 2 min 45 s, 13.8 GB

## Step 2. Generate E13.5 from the seed cells with every Devo model

`t34_infer_model.sh` reads the checkpoint and the `DEVO_*` variables of the model from the registry (`env`, then `env_by_kind["e125"]`; the deployed model runs with u only) and translates them into the options of `t34_run_rollout.sh`, which calls `run_inference_rollout.py` on the window E12.5 to E13.5.

```bash
cd pipeline/embryo/inference
MODEL=v2u_hoct_symdrop_latae200r5_s42 bash t34_infer_model.sh      # every Devo model of the registry
```

- **Inputs:** checkpoint of the run; the zarr store and the seed file of step 1; stage tables; `basis_embryo_train.npz` (latent models)
- **Outputs:** `$DEVO_PAPER_WORK/embryo/predictions/<run>/t34/pred_<model>_tde125_E13.5_unknown.npy` (12,000 x 1,925), `seed_<model>_tde125_unknown.npz`
- **Scripts:** [`pipeline/embryo/inference/t34_infer_model.sh`](../pipeline/embryo/inference/t34_infer_model.sh), [`pipeline/embryo/inference/t34_run_rollout.sh`](../pipeline/embryo/inference/t34_run_rollout.sh)
- **Resources:** 1 GPU, 8 CPUs, 3 min 19 s, 3.5 GB per model

## Step 3. Build the generated pseudobulk tables and the score table

The launcher finds every prediction `pred_<model>_tde125_E13.5_unknown.npy` of the Devo models and of the comparison methods by file name. For each one, `build_pseudobulk_gen.py` groups the generated cells by the cell type of their seed cell and takes the mean per cell type and gene; the E12.5 column is the mean of the seed cells. A prediction of a comparison method has no seed file of its own and is grouped with the seed file of step 1. Generated values are not floored at 0 (`DEVO_NO_CLIP_GEN=1`).

`laststep_metrics.py` then defines the gene set from the real step: the union over cell types of the genes that change from E12.5 to E13.5 (ANOVA on the replicate groups). Every gene of the set is scored in every cell type, on all genes (`all_`) and on the non-linear subset (`nl_`; genes with a peak or dip inside E9.5 to E13.5 in the cell type where they move most). Scores: `step_dir` (fraction of gene and cell type pairs with the correct sign of change), `step_r` (correlation of the change across genes, per cell type), `step_amp` (amplitude ratio), `swing_ctcorr` (per gene, correlation of the change across the 12 cell types) and `top1ct` (fraction of genes whose largest change is in the correct cell type). Rows of the analytic baselines are added (copy, linear extrapolation, mean, resample, data ceiling, 1-NN bulk).

```bash
bash pipeline/embryo/scoring/t34/run_t34_score.sh
```

- **Inputs:** the predictions of step 2 and of the comparison methods (`$DEVO_PAPER_WORK/baselines/predictions/<method>/` and `<method>/t34/`, see for example [CellFlow](2_09_baselines_cellflow.md), [STATE](2_10_baselines_state.md), [Linear](2_08_baselines_linear.md)); `pseudobulk_real_late.npz`, `pseudobulk_real_e125.npz`; `seed_t34_e125_exact.npz`; `resample_e125_3seed.npz` and `dataceil_e125_3seed.npz` of [Copy, Resample, Mean, 1-NN](2_07_baselines_copy_resample_1nn.md)
- **Outputs:** `$DEVO_PAPER_WORK/embryo/scores/t34/pseudobulk_gen_e125_<model>_tde125.npz` per prediction; `$DEVO_PAPER_WORK/embryo/scores/t34/laststep_onestep_anova.csv` (one row per model)
- **Scripts:** [`pipeline/embryo/scoring/t34/run_t34_score.sh`](../pipeline/embryo/scoring/t34/run_t34_score.sh), [`pipeline/embryo/scoring/t34/build_pseudobulk_gen.py`](../pipeline/embryo/scoring/t34/build_pseudobulk_gen.py), [`pipeline/embryo/scoring/t34/laststep_metrics.py`](../pipeline/embryo/scoring/t34/laststep_metrics.py), [`pipeline/embryo/scoring/t34/gen_floor.py`](../pipeline/embryo/scoring/t34/gen_floor.py), [`pipeline/embryo/scoring/t34/select_genes.py`](../pipeline/embryo/scoring/t34/select_genes.py) (tests and thresholds)
- **Resources:** 1 CPU; about 4 s per pseudobulk table and 9 s for the score table of 118 models; less than 2 GB

## Notes

- The sampler of step 2 has no seed.
- The launcher of step 3 names a row by the prediction file, and drops `_bal` from the names of the two linear baselines (`pred_otrajlin_bal_...`, `pred_lincell_bal_...`), so that their rows are `otrajlin` and `lincell`.
- The one-step table that Figures 2D and 2E use (`..._3seed_tde125.npz`) does not come from the predictions of this page. It comes from the separate run of step 5 of [Temporal gene programs](2_13_temporal_gene_programs.md).
<!-- nav -->
[Contents](README.md) | Previous: [Molecular programs: temporal gene programs and genes that reverse at E12.5](2_13_temporal_gene_programs.md) | Next: [Cell-type transitions (Tasks 5 and 6) and transition diagrams](2_15_celltype_transitions.md)
