<!-- nav -->
[Contents](README.md) | Previous: [Attribution of predicted fates to the genes of the source cell](2_16_fate_attribution.md) | Next: [Score cache and benchmark figures](2_18_score_cache_and_benchmark_figures.md)
# Steering toward a specified fate (Task 7)

**Results section:** Devo iterates and steers cell-state transitions across embryogenesis  
**Paragraph of the main text:** "Finally, we asked whether Devo can be directed toward a specified fate ..."  
**Figures:** 2H, 2I (S4E is drawn in [Score cache and benchmark figures](2_18_score_cache_and_benchmark_figures.md))

Task 7 holds the source cells fixed and changes only the cell type label of the target, so that the specified fate is the only variable. The source cells are real progenitors of an early stage, the target stage is E8.5a, and the cells are generated once per specified fate with the same noise. Two fates that were withheld from training, hindbrain and first heart field, are the anchors: each is tested against the alternative fates that the lineage tree reaches from the same source, from sources at successively earlier stages back to E5.5 epiblast. Step 1 draws this lineage tree. Steps 2 and 3 build the source stores and generate the cells with the checkpoints of [Embryo model: training](2_04_embryo_training.md). Step 4 compares the marker genes of generated and real populations (Figure 2I). Steps 5 to 7 score the generated cells and draw Figure 2H. The comparison rows of Task 7 come from [Copy, Resample, Mean, 1-NN](2_07_baselines_copy_resample_1nn.md) and [Text-to-cell generators](2_11_baselines_text_generators.md).

## Step 1. Draw the lineage tree of Figure 2H (left)

The ancestor-descendant graph of the published mouse lineage tree, restricted to the ancestors of the nine E8.5a fates of the task and to the source stages of the task (E5.5, E6.25, E6.5, E7.0, E7.25, E8.0) plus E8.5a. Ringed dots are the source populations. The script writes a horizontal and a vertical version; the figure of the paper uses the vertical version, which is shown here. The configuration of the task (`ladder_config.py`, list `CONFIGS`) takes the fates of each source population from this tree: the two pluripotent sources (E5.5 and E6.25 epiblast) receive all 9 fates, and the six later sources receive the 2 or 3 fates that the tree reaches from them.

![Figure 2H, left](img/Figure2/fig2h_tome_traj_vertical.png)

```bash
python code/embryo/plot_fig2h_tome_traj.py
```

- **Inputs:** `source_data/embryo/tome_edges.csv` (one row per edge: `ancestor`, `descendant`, `weight`, stages, cell types, lineages)
- **Outputs:** `panels/Figure2/fig2h_tome_traj_vertical.pdf`, `fig2h_tome_traj.pdf`
- **Scripts:** [`code/embryo/plot_fig2h_tome_traj.py`](../code/embryo/plot_fig2h_tome_traj.py), [`pipeline/embryo/scoring/t7/ladder_config.py`](../pipeline/embryo/scoring/t7/ladder_config.py) (the 8 source configurations, the anchors, the model rows, and the location of every prediction file)

## Step 2. Build the source stores

Five of the eight configurations read the evaluation zarr store of a stage pair (2,500 cells per stage, fixed draw with seed 42). The script writes these five stores with the function that the one-step inference uses.

```bash
PYTHONPATH=$DEVO_PKG python pipeline/embryo/inference/build_steer_sources.py
```

- **Inputs:** `$DEVO_PAPER_WORK/embryo/datasets/mouse_data/seurat_object_<stage>_processed.h5ad` for E5.5, E6.25, E6.5, E6.75, E7.0, E7.25 and E7.5
- **Outputs:** `$DEVO_PAPER_WORK/embryo/scores/ref/test_zarrs/{E5.5_E6.25,E6.25_E6.5,E6.5_E6.75,E7.0_E7.25,E7.25_E7.5}_unknown.zarr`
- **Scripts:** [`pipeline/embryo/inference/build_steer_sources.py`](../pipeline/embryo/inference/build_steer_sources.py), [`pipeline/embryo/inference/run_inference.py`](../pipeline/embryo/inference/run_inference.py)
- **Resources:** CPU, 2 min 27 s, peak memory 1.8 GB

## Step 3. Generate the cells for every specified fate

For one model, `run_steer_infer.sh` reads the model row of `ladder_config.py` (checkpoint, conditioning mode and variables from the registry), clears every other per-model variable, and calls `run_distal_swap.py` for each of the 8 configurations. That script takes the cells of the source cell type, keeps 250 of them (fixed draw, `numpy.random.RandomState(0)`), sets the target stage to E8.5a, and generates the 250 cells once per fate and once for the label `unknown`. The vector of the specified fate is read from the table of cell type labels that the model was trained with: the file in `DEVO_GF_EMBED_PATH` when the model sets it (arm `gf1h`: the one-hot table), otherwise `GPT_embeddings_growth_factor.tsv`. The torch seed is set to 0 before every fate, so all fates of a source share the noise. The sampler takes 50 Euler steps (`DEVO_FM_STEPS=50`). The deployed model runs with u only.

```bash
export DEVO_PKG=/path/to/devo
MODEL=v2u_hoct_symdrop_latae200r5_s42 bash pipeline/embryo/inference/run_steer_infer.sh     # also _s1, _s2 and every other Devo model
```

- **Inputs:** `$DEVO_PAPER_WORK/embryo/checkpoints/<run_name>/model_step030000.pt`; the source stores of step 2 and two further stores (see Notes); the condition tables in `$DEVO_PAPER_WORK/embryo/datasets/`
- **Outputs:** `$DEVO_PAPER_WORK/embryo/predictions/<run_name>/steer/pred_<name>_<source tag>_<fate>.npy`, 42 files per model, each 250 cells x 1,925 genes. `source_data/embryo/steer_predictions/` holds the 27 files of the three seeds of the deployed model for the source `epi5.5`.
- **Scripts:** [`pipeline/embryo/inference/run_steer_infer.sh`](../pipeline/embryo/inference/run_steer_infer.sh), [`pipeline/embryo/inference/run_distal_swap.py`](../pipeline/embryo/inference/run_distal_swap.py), [`pipeline/embryo/scoring/t7/ladder_config.py`](../pipeline/embryo/scoring/t7/ladder_config.py)
- **Resources:** 1 GPU, 2 min 17 s per model, peak memory 1.6 GB

## Step 4. Draw Figure 2I

Rows are 125 marker genes: for each of the nine fates, the 20 genes with the largest difference between the mean of the real E8.5a cells of that fate and the mean of the real cells of the other eight fates; the union is drawn in the order of the fates. Columns are the nine fates. "Real" is the mean of the real E8.5a cells of a fate. "Generated" is the mean of the 250 cells that were generated from E5.5 epiblast cells with the fate as the condition, averaged over the three seeds. Each panel is z-scored per gene across the nine fates with its own mean and s.d. `build_fig2i_real_centroids.py` computes the real means from the processed stage file of E8.5a; the table that it writes is stored in the repository, so this call is optional.

![Figure 2I](img/Figure2/fig2i_marker_real_vs_gen.png)

```bash
python code/embryo/build_fig2i_real_centroids.py   # optional; needs large_data/embryo_main/seurat_object_E8.5a_processed.h5ad
python code/embryo/plot_fig2i_marker.py
```

- **Inputs:** `source_data/embryo/fig2i_real_E8.5a_fate_means.npz`; `source_data/embryo/steer_predictions/pred_hoct_symdrop_latae200r5_<seed>_epi5.5_<fate>.npy`
- **Outputs:** `panels/Figure2/fig2i_marker_real_vs_gen.pdf`
- **Scripts:** [`code/embryo/build_fig2i_real_centroids.py`](../code/embryo/build_fig2i_real_centroids.py), [`code/embryo/plot_fig2i_marker.py`](../code/embryo/plot_fig2i_marker.py), [`code/embryo/gene_symbols.py`](../code/embryo/gene_symbols.py)

## Step 5. Score fidelity and pairwise separation for every model

`run_t7_score.sh` runs the scorers of this step and of step 6 with `DEVO_NO_CLIP_GEN=1`. `score_fidelity.py`: for each model, each pluripotent source and each specified fate, the fraction of generated cells whose nearest real fate centroid is the specified fate among the 9 fates, the same value for the real cells (ceiling), and three marker correlations. Markers are the 20 genes per fate of step 4 (125 genes in the union). `score_ladder.py`: for each anchor, each source in which the anchor is specified, and each other fate of that source, the cells generated for the two fates are classified as one or the other on the axis between the two real fate centroids (30 genes); the table holds the accuracy (chance 0.5) and the ceiling of the real cells. Both scorers also give each value with the generated side standardised by its own statistics across fates (module `steer_zself.py`), so that every Task 7 number of every method uses one definition.

```bash
bash pipeline/embryo/scoring/t7/run_t7_score.sh
T7_SCORE_MODELS=hoct_ctrl_s42,1nn bash pipeline/embryo/scoring/t7/run_t7_score.sh    # only these models; other rows are kept
```

- **Inputs:** the predictions of step 3; the predictions of the comparison rows in `$DEVO_PAPER_WORK/baselines/predictions/`; `$DEVO_PAPER_WORK/embryo/datasets/mouse_data/seurat_object_E8.5a_processed.h5ad`
- **Outputs:** `$DEVO_PAPER_WORK/embryo/scores/t7/fidelity_metrics_noclip.csv` (18 rows per model), `pairwise_metrics_noclip.csv` (42 rows per model), two text summaries
- **Scripts:** [`pipeline/embryo/scoring/t7/run_t7_score.sh`](../pipeline/embryo/scoring/t7/run_t7_score.sh), [`pipeline/embryo/scoring/t7/score_fidelity.py`](../pipeline/embryo/scoring/t7/score_fidelity.py), [`pipeline/embryo/scoring/t7/score_ladder.py`](../pipeline/embryo/scoring/t7/score_ladder.py), [`pipeline/embryo/scoring/t7/steer_zself.py`](../pipeline/embryo/scoring/t7/steer_zself.py), [`pipeline/embryo/scoring/t34/gen_floor.py`](../pipeline/embryo/scoring/t34/gen_floor.py)
- **Resources:** 4 CPUs; steps 5 and 6 together 1 min 37 s and 1.0 GB for 70 models

## Step 6. Score the deployed model per anchor, alternative fate and source

`score_steer_split.py` averages the generated matrices of the three seeds element by element (the three runs have the same source cells and the same noise) and scores each (anchor, alternative fate, source): the fraction of cells on the side of the specified fate with four standardisations (column `landing_zmk` is drawn), discrimination, distance covered toward the real target (`travel`) and effect size. It is the last command of `run_t7_score.sh`.

```bash
python pipeline/embryo/scoring/t7/score_steer_split.py --model 'hoct_symdrop_latae200r5_s*' \
  --out $DEVO_PAPER_WORK/embryo/scores/t7/steer_split_hoct_symdrop_latae200r5_3seed.csv
```

- **Inputs:** `$DEVO_PAPER_WORK/embryo/predictions/v2u_hoct_symdrop_latae200r5_s{42,1,2}/steer/`; the processed stage file of E8.5a
- **Outputs:** `$DEVO_PAPER_WORK/embryo/scores/t7/steer_split_hoct_symdrop_latae200r5_3seed.csv` (42 rows; copy in `source_data/embryo/`)
- **Scripts:** [`pipeline/embryo/scoring/t7/score_steer_split.py`](../pipeline/embryo/scoring/t7/score_steer_split.py)

## Step 7. Draw Figure 2H (right)

One axis per anchor fate (hindbrain, first heart field). Each thin line is one alternative fate, the thick line is the mean over the alternative fates, and the error bar is the s.e.m. over them. The x position is the difference of the developmental coordinate u between the source stage and E8.5a, and the tick label is the source stage. The script draws two rows: the fraction of cells on the side of the specified fate, and the distance covered toward the real target. The figure of the paper shows the first row.

![Figure 2H, right](img/Figure2/fig2h_steer.png)

```bash
python code/embryo/plot_fig2h_steer.py
```

- **Inputs:** `source_data/embryo/steer_split_hoct_symdrop_latae200r5_3seed.csv` (columns `anchor`, `target`, `du`, `dist_tag`, `landing_zmk`, `travel`)
- **Outputs:** `panels/Figure2/fig2h_steer.pdf`
- **Scripts:** [`code/embryo/plot_fig2h_steer.py`](../code/embryo/plot_fig2h_steer.py)

## Notes

- No script of this repository writes `source_data/embryo/tome_edges.csv` (see [data and software](2_00_data_and_software.md)).
- The configurations `rNE8.0` and `spM8.0` read two stores of E8.0 cells that no script of this repository writes: `mouse_unseen_bifur825.zarr` (cells of four neural cell types of E8.0 and E8.25) and `splanchnic_e8_e825.zarr`. Both must be placed in `$DEVO_PAPER_WORK/embryo/scores/ref/test_zarrs/`. They feed one row each of the 42 rows per model of the pairwise table and of the table of step 6, and no row of the fidelity table or of Figure 2I.
- The steering inference is seeded, in contrast to the benchmark inference.
<!-- nav -->
[Contents](README.md) | Previous: [Attribution of predicted fates to the genes of the source cell](2_16_fate_attribution.md) | Next: [Score cache and benchmark figures](2_18_score_cache_and_benchmark_figures.md)
