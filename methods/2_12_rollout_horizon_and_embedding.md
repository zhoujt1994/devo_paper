<!-- nav -->
[Contents](README.md) | Previous: [Comparison methods: text-to-cell generators (Cell2Sentence and InstructCell)](2_11_baselines_text_generators.md) | Next: [Molecular programs: temporal gene programs and genes that reverse at E12.5](2_13_temporal_gene_programs.md)
# Rollout: accuracy over the horizon and embedding of generated cells

**Results section:** Devo iterates and steers cell-state transitions across embryogenesis  
**Paragraph of the main text:** "The methods diverged when each was applied repeatedly to its own predictions ..."  
**Figures:** S3A, S3B (2C and S2 are drawn in [Score cache and benchmark figures](2_18_score_cache_and_benchmark_figures.md))

Under rollout a model operates only on its own output after the first step, so its errors can accumulate. This page looks at the rollout in two ways. Steps 1 and 2 compare, for the deployed Devo model, the accuracy at each held-out mouse stage after one step from real cells with the accuracy after a rollout from E3.5 (Figure S3A). Steps 3 and 4 place real cells of E13.5 and the cells that Devo, STATE and CellFlow generate for E13.5, in one step and at the end of the rollout, in one embedding (Figure S3B). The inputs are the score tables of [Expression change (Tasks 1 and 2)](2_06_expression_change_scores.md) (step 5) and the predictions of [Benchmark inference](2_05_embryo_benchmark_inference.md) (step 2), [CellFlow](2_09_baselines_cellflow.md) and [STATE](2_10_baselines_state.md).

## Step 1. Collect the one-step and rollout scores per held-out stage

For each of the 6 held-out mouse stages and each of the 3 seeds of the deployed model, the script averages over the cell types with at least 30 generated cells: `delta_pearson` and `pearson` of the one-step table, and `delta_pearson_gensrc` and `pearson` of the rollout table. A stage and seed without such a cell type gets no row; this is the case for the one-step change score at E5.25.

```bash
python pipeline/embryo/scoring/s3/compute_s3_values.py
```

- **Inputs:** `$DEVO_PAPER_WORK/embryo/scores/t12/ev_mouse_<target>.csv`, `ev_mouseroll_<target>.csv`
- **Outputs:** `$DEVO_PAPER_WORK/embryo/scores/s3/s3_values_latent_horizon.csv` (one row per method, metric, target stage and seed; copy in `source_data/embryo/`)
- **Scripts:** [`pipeline/embryo/scoring/s3/compute_s3_values.py`](../pipeline/embryo/scoring/s3/compute_s3_values.py)
- **Resources:** CPU, seconds

## Step 2. Draw Figure S3A

Left: Pearson correlation of the predicted change within cell types. Right: Pearson correlation of the expression profile. Gray: one step from the real preceding stage. Blue: rollout from E3.5, which reaches the held-out stages E5.25, E6.75, E7.75, E8.25, E8.5a and E13.5 after 2, 6, 10, 12, 13 and 18 steps. Lines are means and bands are the s.e.m. over the three training seeds.

![Figure S3A](img/FigureS3/S3A_rollout_depth.png)

```bash
python code/embryo/plot_figS3a_rollout_depth.py
```

- **Inputs:** `source_data/embryo/s3_values_latent_horizon.csv`
- **Outputs:** `panels/FigureS3/S3A_rollout_depth.pdf`, `S3A_plotted_values.csv`
- **Scripts:** [`code/embryo/plot_figS3a_rollout_depth.py`](../code/embryo/plot_figS3a_rollout_depth.py)

## Step 3. Embed real and generated cells of E13.5 together

The script loads all real cells of E13.5 and, for Devo (seed 42), STATE and CellFlow (seed 0), the 2,500 cells of the one-step prediction from E12.5 and the 2,500 cells of the last rollout stage. Each generated population is z-scored per gene with its own mean and s.d. and placed on the mean and s.d. of the real cells. All cells are scaled, reduced by PCA (100 components, `random_state=0`), the significant components are kept (ALLCools `significant_pc_test`, `p_cutoff=0.1`) and embedded with ALLCools `tsne`. The cell type of a generated cell is assigned on the prediction before the z-scoring, with the reference of step 2 of [Expression change (Tasks 1 and 2)](2_06_expression_change_scores.md).

```bash
python pipeline/embryo/scoring/s3/embed_tsne_3methods.py
```

- **Inputs:** `$DEVO_PAPER_WORK/embryo/datasets/mouse_data/seurat_object_E13.5_processed.h5ad`; `$DEVO_PAPER_WORK/embryo/scores/ref/ct_pca_cache/mouse_E13.5.joblib`; six prediction files in `$DEVO_PAPER_WORK/embryo/pred_all/` (`pred_<tag>_E13.5_unknown.npy` and `pred_<tag>_rollout_E13.5_unknown.npy`)
- **Outputs:** `$DEVO_PAPER_WORK/embryo/scores/s3/cache_tsne_3methods_selfz_E13.5.npz` (`emb`, `meth`, `arm`, `ct`; copy in `source_data/embryo/`)
- **Scripts:** [`pipeline/embryo/scoring/s3/embed_tsne_3methods.py`](../pipeline/embryo/scoring/s3/embed_tsne_3methods.py)
- **Resources:** 16 CPUs, 5 to 8 min, peak memory 9 to 12 GB

## Step 4. Draw Figure S3B

One joint t-SNE of 265,124 real E13.5 cells and 15,000 generated cells. Top row: real cells in gray, generated cells coloured by prediction mode (one step or rollout). Bottom row: generated cells coloured by assigned cell type (the 12 most frequent real cell types; other types in gray). Devo and STATE share axis limits that are set by the real cells. CellFlow is drawn on its full range, and the dashed box marks the limits of the other two columns. The script also writes the number of cell types among the generated cells of each method and mode.

![Figure S3B](img/FigureS3/S3B_tsne_E13.5.png)

```bash
python code/embryo/plot_figS3b_tsne.py
```

- **Inputs:** `source_data/embryo/cache_tsne_3methods_selfz_E13.5.npz`
- **Outputs:** `panels/FigureS3/S3B_tsne_E13.5.pdf`, `S3B_cell_type_counts.csv`
- **Scripts:** [`code/embryo/plot_figS3b_tsne.py`](../code/embryo/plot_figS3b_tsne.py), [`code/embryo/pdf_images_to_rgb.py`](../code/embryo/pdf_images_to_rgb.py) (rewrites the embedded images of the PDF as RGB images; needs PyMuPDF)

## Notes

- The embedding of step 3 has no random seed in two places: `significant_pc_test` draws its test cells without a seed, and the t-SNE has no seed. A new run gives the same cells and cell type labels and other coordinates. Figure S3B is drawn from the stored embedding in `source_data/embryo/`.
<!-- nav -->
[Contents](README.md) | Previous: [Comparison methods: text-to-cell generators (Cell2Sentence and InstructCell)](2_11_baselines_text_generators.md) | Next: [Molecular programs: temporal gene programs and genes that reverse at E12.5](2_13_temporal_gene_programs.md)
