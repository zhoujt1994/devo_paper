<!-- nav -->
[Contents](README.md) | Previous: [Benchmark at held-out stages: inference of the Devo models](2_05_embryo_benchmark_inference.md) | Next: [Comparison methods: Copy, Resample, Mean, 1-NN and Data ceiling](2_07_baselines_copy_resample_1nn.md)
# Expression change at held-out stages, one-step and rollout (Tasks 1 and 2)

**Results section:** Devo iterates and steers cell-state transitions across embryogenesis  
**Paragraph of the main text:** "We trained Devo on mouse, zebrafish, and human embryos ..."; "The methods diverged when each was applied repeatedly to its own predictions ..."  
**Figures:** 2B, 2C, S2 (score tables; the panels are drawn in [Score cache and benchmark figures](2_18_score_cache_and_benchmark_figures.md))

Tasks 1 (mouse) and 2 (zebrafish) score the generated cells of a held-out stage against the real cells of that stage. The main measure is the correlation between the predicted and the real change of expression from the preceding stage, within cell types and for the whole population. For a rollout the predicted change is measured against the model's own prediction of the preceding stage. The input is the folder of predictions of [Benchmark inference](2_05_embryo_benchmark_inference.md) (step 2), which holds the Devo models and the comparison methods of the pages 2_07 to 2_11. Steps 1 and 2 compute two reference files from real cells only. Steps 3 and 4 score the predictions. Step 5 collects the scores into one table per held-out stage. These tables feed the score cache (Figures 2B, 2C and S2), [Rollout: accuracy over the horizon](2_12_rollout_horizon_and_embedding.md) and the [ablation](2_19_ablation.md). Step 3 also stores the cell type of every generated cell, which [Cell-type transitions](2_15_celltype_transitions.md) reads.

## Step 1. Select the temporal genes of every mouse stage pair

For a pair of consecutive stages, every gene is tested between the cells of the two stages with the Wilcoxon rank-sum test, and the genes are ranked by the absolute statistic. The scorer reads the 50 top genes. `--mode perct` runs the same test within every cell type that has at least 20 cells at both stages. Zebrafish has no stored file: the scorer computes the temporal genes of a zebrafish pair with the same test at run time.

```bash
python pipeline/embryo/scoring/t12/compute_ranksum_degs.py
python pipeline/embryo/scoring/t12/compute_ranksum_degs.py --mode perct
```

- **Inputs:** `$DEVO_PAPER_WORK/embryo/datasets/mouse_data/seurat_object_<stage>_processed.h5ad`
- **Outputs:** `$DEVO_PAPER_WORK/embryo/scores/ref/degs/<source>_<target>.npz` and `.npy`; `$DEVO_PAPER_WORK/embryo/scores/ref/degs_perct/<source>_<target>.pkl` (18 mouse pairs each)
- **Scripts:** [`pipeline/embryo/scoring/t12/compute_ranksum_degs.py`](../pipeline/embryo/scoring/t12/compute_ranksum_degs.py)
- **Resources:** CPU; less than 1 min per pair

## Step 2. Build the reference for the cell-type assignment

A generated cell has no cell type label. Per species and stage, the script standardises all real cells per gene, reduces them by PCA (100 components, `random_state=0`), keeps the significant components (ALLCools `significant_pc_test`, `p_cutoff=0.1`) and builds a pynndescent index with 15 neighbours on them. A generated cell is projected into this space and takes the majority label of its 15 nearest real cells. A stage with too few cells or cell types gets no file (mouse E3.5 and E4.5, zebrafish hpf3.3); for such a stage the scorer uses nearest neighbours in the space of the 1,925 genes.

```bash
python pipeline/embryo/scoring/t12/build_ct_pca_cache.py mouse E8.25      # one call per mouse and zebrafish stage
python pipeline/embryo/scoring/t12/build_ct_pca_cache.py zebrafish hpf11
STAGES=ref bash pipeline/embryo/scoring/run_eval.sh                       # steps 1 and 2 for all stages (and the reference tables of Tasks 3 and 4)
```

- **Inputs:** `$DEVO_PAPER_WORK/embryo/datasets/<species>_data/seurat_object_<stage>_processed.h5ad`
- **Outputs:** `$DEVO_PAPER_WORK/embryo/scores/ref/ct_pca_cache/<species>_<stage>.joblib`
- **Scripts:** [`pipeline/embryo/scoring/t12/build_ct_pca_cache.py`](../pipeline/embryo/scoring/t12/build_ct_pca_cache.py); [`pipeline/embryo/scoring/build_pca_cache.py`](../pipeline/embryo/scoring/build_pca_cache.py) (the same builder under a second name, which the organoid benchmark calls); [`pipeline/embryo/scoring/run_eval.sh`](../pipeline/embryo/scoring/run_eval.sh)
- **Resources:** 8 CPUs; mouse E8.25 and zebrafish hpf11 together less than 2 min; 32 GB (mouse) or 48 GB (zebrafish) requested

## Step 3. Score the predictions that consist of cells

`score_arms.py` calls the scorer `analyze_comprehensive.py` once per (task, stage pair) with a roster of prediction tags, and `scores_store.py` splits the rows into one file per model. The four tasks are `T1` and `T2` (one-step) and `T1roll` and `T2roll` (rollout). The scorer assigns a cell type to every generated cell (step 2), stores the labels in the label cache, and writes one row per (model, target stage, cell type) for the cell types with at least 30 real cells at the target stage. Columns:

| columns | content |
|---|---|
| `pearson`, `cosine_sim`, `r2` | generated against real mean profile of the cell type, all genes |
| `delta_pearson`, `fc_pearson` | Pearson r of (target - source) and of log2((target + 0.01) / (source + 0.01)) over the 50 temporal genes of the pair; the source is the real mean profile of the cell type at the source stage |
| `*_gensrc` | the same with the generated change measured against the model's own prediction of the source stage (rollout) |
| `*_ctdeg` | the same over the temporal genes ranked within the cell type |
| `*_pop`, `*_pop_gensrc` | the same on the mean over all cells |
| `deg_auroc`, `deg_aupr` | recovery of the 100 genes with the largest real change |
| `marker_gene_corr`, `marker_ct_corr`, `proportion_corr`, `ct_coverage*`, `ct_separation*` | marker structure, composition and diversity |

A change value of a cell type needs at least 30 real source cells of the type (`--min_real_src`, column `n_real_src`), and a `*_gensrc` value needs at least 30 generated source cells (`--min_gen_src`, column `n_gen_src`). The launcher uses these defaults for the trained models, for the first draw of each sampling baseline and for all rollout rows. It scores the replicate draws `*_r0`, `*_r1`, `*_r2` of `1nn_sc_pop_*`, `dataceil_*` and `resamplectfulln2500_*` with `--min_real_src 1`, and the copy floors (`copyexact*`, `copy_source_alltime_hoct*`) and the replicate draws of `1nn_sc_ct_*` and `traj_linear_adj_alltime*` with `--min_real_src 1 --min_gen_src 0`. Generated values are scored as written, without a floor at 0.

```bash
STAGES=floors bash pipeline/embryo/scoring/t12/run_score_t12.sh    # floors and baselines (pages 2_07 and 2_08)
STAGES=arms   bash pipeline/embryo/scoring/t12/run_score_t12.sh    # Devo, STATE and CellFlow models of the registry
# one family or one roster:
python pipeline/embryo/scoring/t12/score_arms.py --task T1roll --family devo
```

- **Inputs:** `$DEVO_PAPER_WORK/embryo/pred_all/`; the reference files of steps 1 and 2; the processed stage files
- **Outputs:** `$DEVO_PAPER_WORK/embryo/scores/store/{T1,T1roll,T2,T2roll}/<target>/<tag>.csv`; assigned labels in `$DEVO_PAPER_WORK/embryo/scores/ct_label_cache/`
- **Scripts:** [`pipeline/embryo/scoring/t12/run_score_t12.sh`](../pipeline/embryo/scoring/t12/run_score_t12.sh), [`pipeline/embryo/scoring/t12/score_arms.py`](../pipeline/embryo/scoring/t12/score_arms.py), [`pipeline/embryo/scoring/t12/analyze_comprehensive.py`](../pipeline/embryo/scoring/t12/analyze_comprehensive.py), [`pipeline/embryo/scoring/t12/scores_store.py`](../pipeline/embryo/scoring/t12/scores_store.py), [`pipeline/embryo/scoring/t12/ct_label_cache.py`](../pipeline/embryo/scoring/t12/ct_label_cache.py)
- **Resources:** CPU; peak memory 9.4 GB for the largest pair (E13.5:E12.5) and 1.5 GB for E7.75:E7.5 (9 model-pair scorings in 35 s); 64 GB requested

## Step 4. Score the bulk baselines

The mean, nearest-condition and linear bulk baselines ([Copy, Resample, Mean, 1-NN](2_07_baselines_copy_resample_1nn.md), [Linear](2_08_baselines_linear.md)) predict one profile per cell type and one profile of the whole population. They have no cells, so no cell type is assigned. `score_bulk_baselines.py` scores the predicted profiles against the real mean profiles with the formulas of the scorer of step 3. Cell types with at least 10 real target cells are scored. The composition columns are empty for these methods.

```bash
STAGES=bulk bash pipeline/embryo/scoring/t12/run_score_t12.sh
```

- **Inputs:** `$DEVO_PAPER_WORK/embryo/pred_all/pred_{mean_bulk,1nn_bulk,linbulk}_*`; `$DEVO_PAPER_WORK/embryo/scores/ref/degs/`; the processed stage files
- **Outputs:** `$DEVO_PAPER_WORK/embryo/scores/store/{T1,T2}/<target>/{mean_bulk,1nn_bulk,linbulk}[_zebra].csv`
- **Scripts:** [`pipeline/embryo/scoring/t12/score_bulk_baselines.py`](../pipeline/embryo/scoring/t12/score_bulk_baselines.py), [`pipeline/embryo/scoring/t12/run_score_t12.sh`](../pipeline/embryo/scoring/t12/run_score_t12.sh)

## Step 5. Collect one table per held-out stage

The per-model files of a task and target stage are concatenated into one table.

```bash
STAGES=collect bash pipeline/embryo/scoring/t12/run_score_t12.sh
# all of steps 3 to 5, with the link step of the previous page:
bash pipeline/embryo/scoring/t12/run_score_t12.sh
```

- **Inputs:** `$DEVO_PAPER_WORK/embryo/scores/store/<task>/<target>/*.csv`
- **Outputs:** `$DEVO_PAPER_WORK/embryo/scores/t12/ev_{mouse,mouseroll,zebra,zebraroll}_<target>.csv` (22 tables)
- **Scripts:** [`pipeline/embryo/scoring/t12/scores_store.py`](../pipeline/embryo/scoring/t12/scores_store.py), [`pipeline/embryo/scoring/t12/run_score_t12.sh`](../pipeline/embryo/scoring/t12/run_score_t12.sh)

## Notes

- The rollout scoring of step 3 must be finished before the rollout pass of [Cell-type transitions](2_15_celltype_transitions.md), which only reads the stored labels of the generated source cells.
- Mouse E4.5 has no reference of step 2. The scorer therefore stores no labels for the generated source cells of the pair E4.5 to E5.25.
<!-- nav -->
[Contents](README.md) | Previous: [Benchmark at held-out stages: inference of the Devo models](2_05_embryo_benchmark_inference.md) | Next: [Comparison methods: Copy, Resample, Mean, 1-NN and Data ceiling](2_07_baselines_copy_resample_1nn.md)
