<!-- nav -->
[Contents](README.md) | Previous: [Rollout: accuracy over the horizon and embedding of generated cells](2_12_rollout_horizon_and_embedding.md) | Next: [Molecular programs: cell-type specificity and non-linear dynamics (Tasks 3 and 4)](2_14_celltype_specificity_scores.md)
# Molecular programs: temporal gene programs and genes that reverse at E12.5

**Results section:** Devo iterates and steers cell-state transitions across embryogenesis  
**Paragraph of the main text:** "We next asked whether the generated trajectories reproduce the molecular programs of development ..."  
**Figures:** 2D, 2E

This page asks whether the generated cells reproduce the temporal expression programs of mouse organogenesis, E9.5 to E13.5, in 12 cell types. Step 1 builds the real table of mean expression per cell type and stage. Steps 2 and 3 select genes from this real table only: the temporal programs of Figure 2D, and the (gene, cell type) pairs with a peak or dip at E12.5 of Figure 2E. Steps 4 and 5 generate cells with the deployed model of [Embryo model: training](2_04_embryo_training.md): a rollout from real E9.5 cells, and a one-step prediction of the held-out stage E13.5 from real E12.5 cells. Step 6 turns the generated cells into tables with the layout of the real table. Steps 7 and 8 draw the two panels. The benchmark scores on the same step E12.5 to E13.5 for all methods (Tasks 3 and 4, Figure S4B) are in [Cell-type specificity and non-linear dynamics](2_14_celltype_specificity_scores.md), which reuses the real table of step 1.

## Step 1. Build the real pseudobulk tables

For each of the 12 cell types of the panel (`config.py`) and each stage of a window, the script stores the mean log-normalised expression of the 1,925 genes over all real cells, the fraction of cells that express each gene, and the mean inside disjoint random groups of the cells (generator seed 0). These groups serve as replicates in every later test, because the stages have no embryo-level replicates. The window `late` (E9.5 to E13.5) uses 3 groups; the window `e125` (E12.5 and E13.5) uses 6.

```bash
cd pipeline/embryo/scoring/t34
python build_pseudobulk.py --window late
python build_pseudobulk.py --window e125 --n_reps 6
```

- **Inputs:** `$DEVO_PAPER_WORK/embryo/datasets/mouse_data/seurat_object_<stage>_processed.h5ad`, E9.5 to E13.5
- **Outputs:** `$DEVO_PAPER_WORK/embryo/scores/t34/pseudobulk_real_late.npz` (copy in `source_data/embryo/`), `pseudobulk_real_e125.npz`
- **Scripts:** [`pipeline/embryo/scoring/t34/build_pseudobulk.py`](../pipeline/embryo/scoring/t34/build_pseudobulk.py), [`pipeline/embryo/scoring/t34/config.py`](../pipeline/embryo/scoring/t34/config.py) (windows, the 12 cell types, replicate rule, folders)
- **Resources:** 1 CPU; `late` 2 min 52 s and 1.0 GB; `e125` 44 s and 0.8 GB

## Step 2. Select the temporal genes of Figure 2D

A gene is temporally dynamic in a cell type if it is expressed, has a sufficient amplitude over the stages, and passes a one-way ANOVA across stages on the replicate groups (FDR within the cell type). Genes are grouped into three tiers: shared (dynamic in most cell types with concordant profiles; split into up and down), restricted (dynamic in a subset of cell types) and specific (dynamic in one cell type; one block per cell type). `--per_block 7` keeps 7 genes per block.

```bash
cd pipeline/embryo/scoring/t34
python select_genes.py --window late --per_block 7
```

- **Inputs:** `$DEVO_PAPER_WORK/embryo/scores/t34/pseudobulk_real_late.npz`
- **Outputs:** `$DEVO_PAPER_WORK/embryo/scores/t34/layout_late_top7.npz` (copy in `source_data/embryo/`), `selected_genes_late_top7.csv`
- **Scripts:** [`pipeline/embryo/scoring/t34/select_genes.py`](../pipeline/embryo/scoring/t34/select_genes.py)
- **Resources:** 1 CPU, less than 1 min

## Step 3. Select the genes that reverse at E12.5 (Figure 2E)

An event is a (gene, cell type) pair whose real profile changes direction at the last step: it rises to E12.5 and falls to E13.5 (peak), or the opposite (dip). The same order must hold in every replicate group, in addition to the filters of step 2. `--all_genes` searches all 1,925 genes. The layout keeps the strongest cell type per gene and direction: 38 events (28 peaks and 10 dips).

```bash
cd pipeline/embryo/scoring/t34
python select_nonmono.py --window late --mode reversal_last --all_genes
```

- **Inputs:** `$DEVO_PAPER_WORK/embryo/scores/t34/pseudobulk_real_late.npz`
- **Outputs:** `$DEVO_PAPER_WORK/embryo/scores/t34/layout_nonmono_late_rev_all.npz` (copy in `source_data/embryo/`), `events_nonmono_late_rev_all.csv`
- **Scripts:** [`pipeline/embryo/scoring/t34/select_nonmono.py`](../pipeline/embryo/scoring/t34/select_nonmono.py)
- **Resources:** 1 CPU, less than 1 min

## Step 4. Roll the deployed model out from E9.5

The launcher draws 12,000 real E9.5 cells over the 12 cell types and generates E10.5, E11.5, E12.5 and E13.5 one after the other; each generated stage is the source of the next one. It runs the deployed model with u only (`DEVO_NO_TEXT_EMBED=1`) and the latent variables of the model. The evaluation zarr store with the seed cells is built on the first call and reused by the three seeds, so the three runs start from the same cells.

```bash
cd pipeline/embryo/inference
NAME=v2u_hoct_symdrop_latae200r5_s42 bash t34_run_rollout_late.sh      # also _s1 and _s2
```

- **Inputs:** checkpoint of the run; mouse stage files E9.5 to E13.5; stage tables; `$DEVO_PAPER_WORK/embryo/latent/basis_embryo_train.npz`
- **Outputs:** `$DEVO_PAPER_WORK/embryo/predictions/<run>/t34/pred_<run>_uonly_td95_<stage>_unknown.npy` (4 stages), `seed_<run>_uonly_td95_unknown.npz`
- **Scripts:** [`pipeline/embryo/inference/t34_run_rollout_late.sh`](../pipeline/embryo/inference/t34_run_rollout_late.sh), [`pipeline/embryo/inference/run_inference_rollout.py`](../pipeline/embryo/inference/run_inference_rollout.py)
- **Resources:** 1 GPU, 16 CPUs, about 3 min and 6.3 GB per seed

## Step 5. Predict E13.5 in one step from real E12.5 cells

The one-step counterpart of step 4: same checkpoint, sampler settings and cell types, so that the two predictions differ only in whether the input is real or generated. It draws its own 12,000 real E12.5 cells. This run is separate from the benchmark run of Tasks 3 and 4.

```bash
cd pipeline/embryo/inference
NAME=v2u_hoct_symdrop_latae200r5_s42 bash t34_run_onestep_late.sh      # also _s1 and _s2
```

- **Inputs:** as step 4 (stage files E12.5 and E13.5)
- **Outputs:** `$DEVO_PAPER_WORK/embryo/predictions/<run>/t34/pred_<run>_uonly_1sE13.5_E13.5_unknown.npy`, `seed_<run>_uonly_1sE13.5_unknown.npz`
- **Scripts:** [`pipeline/embryo/inference/t34_run_onestep_late.sh`](../pipeline/embryo/inference/t34_run_onestep_late.sh)
- **Resources:** 1 GPU, 16 CPUs, about 3 min and 3.0 GB per seed

## Step 6. Build the generated pseudobulk tables

`build_pseudobulk_gen.py` groups the generated cells by the cell type of their seed cell and takes the mean per cell type and gene, with the layout of the real table. For each seed it writes the `late` table from the rollout of step 4 and the `e125` table from the one-step run of step 5. `avg_seeds_pseudobulk.py` writes the mean over the 3 seeds. Generated values are floored at 0 in this step (`DEVO_NO_CLIP_GEN` is not set; module `gen_floor.py`).

```bash
bash pipeline/embryo/scoring/t34/build_fig2de_pseudobulk.sh
```

- **Inputs:** the predictions of steps 4 and 5; the two real tables of step 1
- **Outputs:** `$DEVO_PAPER_WORK/embryo/scores/t34/fig2de/pseudobulk_gen_late_hoct_symdrop_latae200r5_3seed_td95.npz` and `pseudobulk_gen_e125_hoct_symdrop_latae200r5_3seed_tde125.npz` (copies in `source_data/embryo/`), and 6 per-seed files
- **Scripts:** [`pipeline/embryo/scoring/t34/build_fig2de_pseudobulk.sh`](../pipeline/embryo/scoring/t34/build_fig2de_pseudobulk.sh), [`pipeline/embryo/scoring/t34/build_pseudobulk_gen.py`](../pipeline/embryo/scoring/t34/build_pseudobulk_gen.py), [`pipeline/embryo/scoring/t34/avg_seeds_pseudobulk.py`](../pipeline/embryo/scoring/t34/avg_seeds_pseudobulk.py), [`pipeline/embryo/scoring/t34/gen_floor.py`](../pipeline/embryo/scoring/t34/gen_floor.py)
- **Resources:** CPU, 8 s, less than 2 GB

## Step 7. Draw Figure 2D

Heat maps of gene x (cell type x stage) for 12 cell types and 81 genes: genes that rise or fall in all cell types, then one block per cell type for the genes that are specific to it (the rows of the tier "restricted" are not drawn). The script draws three panels: real cells, the Devo rollout from E9.5, and the one-step prediction of E13.5. The figure of the paper shows the real panel and one Devo panel. A shared gene is centred within each cell type on its mean over the stages; a specific gene is centred on the mean over the stages of its cell type; every gene is divided by its s.d. Real and generated panels are scaled from their own values. The colour limit is 3 s.d.

![Figure 2D](img/Figure2/fig2d_temporal_grid.png)

```bash
python code/embryo/plot_fig2d_temporal_grid.py
```

- **Inputs:** `source_data/embryo/layout_late_top7.npz`, `pseudobulk_real_late.npz`, `pseudobulk_gen_late_hoct_symdrop_latae200r5_3seed_td95.npz`, `pseudobulk_gen_e125_hoct_symdrop_latae200r5_3seed_tde125.npz`
- **Outputs:** `panels/Figure2/fig2d_temporal_grid.pdf`
- **Scripts:** [`code/embryo/plot_fig2d_temporal_grid.py`](../code/embryo/plot_fig2d_temporal_grid.py), [`code/embryo/temporal_common.py`](../code/embryo/temporal_common.py) (constants and scaling of Figures 2D and 2E), [`code/embryo/gene_symbols.py`](../code/embryo/gene_symbols.py) (mouse symbols for the axis labels)

## Step 8. Draw Figure 2E

The 38 (gene, cell type) pairs of step 3 over E9.5 to E13.5. The script draws three panels: real, rollout from E9.5, and "direct from E12.5", in which only E13.5 is predicted and the columns E9.5 to E12.5 are the real values. Each row of each panel is centred on its own mean and divided by its own s.d. The narrow strip beside a predicted panel gives the class of its last step (E12.5 to E13.5) against the real last step. The figure of the paper shows the real panel and one Devo panel. The script also writes a table with summary statistics of each predicted panel, for example the fraction of rows whose last step has the real direction.

![Figure 2E](img/Figure2/fig2e_nonmono.png)

```bash
python code/embryo/plot_fig2e_nonmono.py
```

- **Inputs:** `source_data/embryo/layout_nonmono_late_rev_all.npz` and the three pseudobulk files of step 7
- **Outputs:** `panels/Figure2/fig2e_nonmono.pdf`, `fig2e_nonmono_summary.csv`
- **Scripts:** [`code/embryo/plot_fig2e_nonmono.py`](../code/embryo/plot_fig2e_nonmono.py), [`code/embryo/temporal_common.py`](../code/embryo/temporal_common.py)

## Notes

- The sampler of steps 4 and 5 has no seed, and the seed cells of both steps are a random draw. A new run gives other cells and another draw of the same distribution.
- The tables of step 6 are computed with a floor at 0 on the generated values. The score table of Tasks 3 and 4 is computed without it.
<!-- nav -->
[Contents](README.md) | Previous: [Rollout: accuracy over the horizon and embedding of generated cells](2_12_rollout_horizon_and_embedding.md) | Next: [Molecular programs: cell-type specificity and non-linear dynamics (Tasks 3 and 4)](2_14_celltype_specificity_scores.md)
