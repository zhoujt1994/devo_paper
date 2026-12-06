<!-- nav -->
[Contents](README.md) | Previous: [Expression change at held-out stages, one-step and rollout (Tasks 1 and 2)](2_06_expression_change_scores.md) | Next: [Comparison methods: Linear sc and Linear bulk](2_08_baselines_linear.md)
# Comparison methods: Copy, Resample, Mean, 1-NN and Data ceiling

**Results section:** Devo iterates and steers cell-state transitions across embryogenesis  
**Paragraph of the main text:** "We trained Devo on mouse, zebrafish, and human embryos ..."  
**Figures:** none on this page (the predictions of this page enter Figures 2B, 2C, 2F, S2 and S4)

The benchmark compares Devo with reference rows that need no training. This page writes the predictions of five of them. Copy returns the source cells. Resample draws real cells of the source stage. Mean and 1-NN use the training stages only. The Data ceiling draws real cells of the target stage and gives the score of a perfect method at the same number of cells. The inputs are the processed atlas ([preprocessing](2_01_embryo_atlases_and_gene_panel.md)), the text embeddings of the cell type names ([condition tables](2_03_embryo_conditions_and_training_data.md)) and the evaluation zarrs ([inference](2_05_embryo_benchmark_inference.md)). Step 1 is one launcher for all rows of Tasks 1, 2, 5, 6 and of the rollout. Steps 2 to 6 describe each row and its own command. Steps 7 and 8 write the rows of Tasks 3 and 4 and of Task 7. No score is computed here: the predictions are scored on the pages of [Tasks 1 and 2](2_06_expression_change_scores.md), [Tasks 3 and 4](2_14_celltype_specificity_scores.md), [Tasks 5 and 6](2_15_celltype_transitions.md) and [Task 7](2_17_steering.md).

Paths that start with `work/` are below `$DEVO_PAPER_WORK`. Every prediction of Tasks 1, 2, 5 and 6 is a float32 array of 2,500 cells x 1,925 genes in log1p units, with the name `work/baselines/predictions/<method>/pred_<tag>_<target>_unknown.npy`.

## Step 1. Run every non-learned generator with one launcher

`make_baselines.sh` runs the generators of steps 2 to 6 of this page and of steps 1 to 3 of [Linear sc and Linear bulk](2_08_baselines_linear.md), for mouse, for zebrafish or for both. It then links three tags to the names that the scorers read (`copyroll_rollout`, `copyroll_zebra_rollout`, and the zebrafish `copy_source`). A row with a random draw has a first draw (seed 0) and three replicate draws `_r0`, `_r1`, `_r2` (seeds 1000, 1001, 1002). The benchmark tables average the first draw, r0 and r1. For mouse, the three held-out cell types (first heart field, forebrain/midbrain, hindbrain) are removed from every pool by default (`DEVO_HELDOUT_CT=1`); the exception is stated in step 4.

```bash
bash pipeline/baselines/inference/make_baselines.sh both      # or: mouse | zebrafish
```

- **Inputs:** `work/embryo/zarr/devo_<species>_ot_alltime_data.zarr`; `work/embryo/datasets/<species>_data/seurat_object_<stage>_processed.h5ad`; `work/embryo/datasets/GPT_embeddings_growth_factor.tsv`; `work/embryo/scores/ref/test_zarrs/`; `work/embryo/scores/ref/test_zarrs_rollout/`
- **Outputs:** `work/baselines/predictions/{copy,resample,data_ceiling,mean_bulk,1nn_bulk,1nn_sc,linear_sc,linear_bulk,linear_bulk_sc}/`
- **Scripts:** [`pipeline/baselines/inference/make_baselines.sh`](../pipeline/baselines/inference/make_baselines.sh); helper modules [`lib/paths.sh`](../pipeline/baselines/lib/paths.sh) and [`lib/bpaths.py`](../pipeline/baselines/lib/bpaths.py) (locations), [`lib/stages.py`](../pipeline/baselines/lib/stages.py) (stages and test pairs), [`lib/atlas_io.py`](../pipeline/baselines/lib/atlas_io.py) (reader of the processed atlas)
- **Resources:** 1 CPU, no GPU; peak memory 23 GB (mouse) and 9 GB (zebrafish); about 15 min for both species

## Step 2. Copy: the source cells, unchanged

`gen_copy_exact.py` writes frame 0 of each evaluation zarr (2,500 source cells) as the prediction, so that row i of the prediction is row i of the source. Tasks 5 and 6 need this row correspondence. `gen_copy_rollout.py` writes the matched floor of the rollout: the real cells that start the chain are written unchanged at every later stage (18 stages for mouse, 14 for zebrafish).

```bash
python pipeline/baselines/inference/gen_copy_exact.py mouse        # and: zebrafish
python pipeline/baselines/inference/gen_copy_rollout.py mouse      # and: zebrafish
```

- **Inputs:** `work/embryo/scores/ref/test_zarrs/[zebrafish_]<source>_<target>_unknown.zarr`; `work/embryo/scores/ref/test_zarrs_rollout/rollout_E3.5_to_E13.5_unknown.zarr`, `zebrafish_rollout_hpf3.3_to_hpf24_unknown.zarr`
- **Outputs:** `work/baselines/predictions/copy/pred_copyexact[_zebra]_<target>_unknown.npy` (6 mouse and 5 zebrafish targets); `pred_copyroll_<stage>_unknown.npy`
- **Scripts:** [`pipeline/baselines/inference/gen_copy_exact.py`](../pipeline/baselines/inference/gen_copy_exact.py), [`pipeline/baselines/inference/gen_copy_rollout.py`](../pipeline/baselines/inference/gen_copy_rollout.py)
- **Resources:** CPU, below 1 GB, a few seconds

## Step 3. Resample: real cells of the source stage

The Resample row has two halves. The per-cell-type half is written here. `gen_resample_perct.py` draws 2,500 real target cells to fix the cell type of each row, and fills each row with a random cell of that type from the source stage. A cell type with fewer than 30 cells in the source stage is replaced by the nearest type that is present, by cosine similarity of the text embeddings of the cell type names. The population half is a draw of 2,500 cells from the whole source stage (tag `copy_source`); step 2 of [Linear sc and Linear bulk](2_08_baselines_linear.md) writes it. The population metrics do not use the per-cell-type half, because that half is given the composition of the target.

```bash
for R in "" r0 r1 r2; do DEVO_REP=$R python pipeline/baselines/inference/gen_resample_perct.py mouse; done   # and: zebrafish
```

- **Inputs:** processed atlas of the source and target stages; `work/embryo/datasets/GPT_embeddings_growth_factor.tsv`; the evaluation zarrs (list of pairs)
- **Outputs:** `work/baselines/predictions/resample/pred_resamplectfulln2500_<species>[_r<k>]_<target>_unknown.npy`
- **Scripts:** [`pipeline/baselines/inference/gen_resample_perct.py`](../pipeline/baselines/inference/gen_resample_perct.py)
- **Resources:** CPU, 13 GB, 88 s per draw (mouse)

## Step 4. 1-NN (cell retrieval): real cells of the nearest training stage

The row also has two halves. For the per-cell-type half, `gen_1nn_t1t2.py` draws 2,500 real target cells to fix the cell type of each row. It fills each row with a real cell of that type from the training stage that is nearest in time among the stages where the type has at least 30 cells. A type that no training stage supplies is replaced by the nearest available type (text embedding). The script writes all four draws. For the population half, `compute_mean_knn_baselines.py` draws 2,500 cells from the nearest training stage without regard to cell type. The launcher makes the first draw of this half with `DEVO_HELDOUT_CT=1` and the replicate draws with `DEVO_HELDOUT_CT=0`, so the mouse pools of r0, r1 and r2 contain the three held-out cell types.

```bash
python pipeline/baselines/inference/gen_1nn_t1t2.py mouse                                   # and: zebrafish
python pipeline/baselines/inference/compute_mean_knn_baselines.py mouse                     # and: zebrafish
for R in r0 r1 r2; do DEVO_HELDOUT_CT=0 DEVO_REP=$R python pipeline/baselines/inference/compute_mean_knn_baselines.py mouse; done
```

- **Inputs:** processed atlas of the training stages and of the targets; `work/embryo/datasets/GPT_embeddings_growth_factor.tsv`
- **Outputs:** `work/baselines/predictions/1nn_sc/pred_1nn_sc_ct_<species>[_r<k>]_<target>_unknown.npy`, `pred_1nn_sc_pop_<species>[_r<k>]_<target>_unknown.npy`
- **Scripts:** [`pipeline/baselines/inference/gen_1nn_t1t2.py`](../pipeline/baselines/inference/gen_1nn_t1t2.py), [`pipeline/baselines/inference/compute_mean_knn_baselines.py`](../pipeline/baselines/inference/compute_mean_knn_baselines.py)
- **Resources:** CPU; per-cell-type half 23 GB and 42 s (mouse); population half 12 GB and 8 s

## Step 5. Data ceiling: real cells of the target stage

`gen_data_ceiling.py` draws 2,500 real cells of the target stage without replacement and writes them as a prediction, in four draws (seeds 0, 1000, 1001, 1002). The drawn cells are a subset of the population that the scorer uses as reference. The row therefore measures the sampling noise of 2,500 cells and is not an out-of-sample estimate.

```bash
python pipeline/baselines/inference/gen_data_ceiling.py mouse      # and: zebrafish
```

- **Inputs:** `work/embryo/datasets/<species>_data/seurat_object_<target>_processed.h5ad`
- **Outputs:** `work/baselines/predictions/data_ceiling/pred_dataceil_<species>[_r<k>]_<target>_unknown.npy`
- **Scripts:** [`pipeline/baselines/inference/gen_data_ceiling.py`](../pipeline/baselines/inference/gen_data_ceiling.py)
- **Resources:** CPU, 10 GB, 8 s (mouse)

## Step 6. Mean (bulk) and 1-NN (bulk): pseudobulk profiles of the training stages

`build_bulk_mean_1nn.py` writes profiles and no cells. Mean (bulk) is the mean over the training stages of the pseudobulk of a cell type, and of the pooled pseudobulk for the population. 1-NN (bulk) is the pseudobulk of a cell type at the nearest training stage where the type has at least 30 cells, and the pooled pseudobulk of the nearest training stage for the population. For a target cell type that no training stage supplies, 1-NN (bulk) takes the nearest available type (text embedding); this substitution is not made for Mean (bulk). There is no random draw. A bulk scorer compares these files with real pseudobulk on the page of [Tasks 1 and 2](2_06_expression_change_scores.md).

```bash
python pipeline/baselines/inference/build_bulk_mean_1nn.py mouse   # and: zebrafish
```

- **Inputs:** processed atlas of the training stages and of the targets; `work/embryo/datasets/GPT_embeddings_growth_factor.tsv`
- **Outputs:** `work/baselines/predictions/mean_bulk/pred_mean_bulk_{ct,pop}{_hoct|_zebra}_<target>_unknown.{npz,npy}`; `work/baselines/predictions/1nn_bulk/pred_1nn_bulk_{ct,pop}{_hoct|_zebra}_<target>_unknown.{npz,npy}` (`ct`: one profile per cell type and the list of cell types; `pop`: one vector)
- **Scripts:** [`pipeline/baselines/inference/build_bulk_mean_1nn.py`](../pipeline/baselines/inference/build_bulk_mean_1nn.py)
- **Resources:** CPU, 20 GB, 39 s (mouse)

## Step 7. Resample and Data ceiling of Tasks 3 and 4

Tasks 3 and 4 score one interval, mouse E12.5 to the held-out stage E13.5, on 12 cell types. For each cell type, `build_resample_t34.py` draws 1,000 real cells with replacement and takes their mean, in 3 repeats. The number 1,000 equals the number of seed cells per cell type that the models receive. `--which resample` draws from E12.5 and `--which dataceil` draws from E13.5. The random generator of cell type k and repeat s is `default_rng(10000 + 100*s + k)`. On this interval the training stage nearest to E13.5 is E12.5, so the Resample row is also the 1-NN (cell retrieval) row.

```bash
python pipeline/baselines/inference/build_resample_t34.py
python pipeline/baselines/inference/build_resample_t34.py --which dataceil
```

- **Inputs:** `work/embryo/datasets/mouse_data/seurat_object_E12.5_processed.h5ad`, `seurat_object_E13.5_processed.h5ad`
- **Outputs:** `work/baselines/predictions/resample/t34/resample_e125_3seed.npz`; `work/baselines/predictions/data_ceiling/t34/dataceil_e125_3seed.npz` (array `mean`: 12 cell types x 3 repeats x 1,925 genes)
- **Scripts:** [`pipeline/baselines/inference/build_resample_t34.py`](../pipeline/baselines/inference/build_resample_t34.py); helper module [`lib/t34_panel.py`](../pipeline/baselines/lib/t34_panel.py) (the 12 cell types)
- **Resources:** CPU, below 10 GB, about 1 min per call

## Step 8. Copy, 1-NN and Data ceiling of Task 7

Task 7 asks for a specified fate from a given source population. `gen_baseline_t7.py` loops over the source configurations of the task (source stage, source cell type, list of fates) and takes the first 250 cells of the source cell type as source. Copy returns these cells for every fate. 1-NN finds the cell type of the source stage whose text embedding is nearest to the specified fate (cell types with at least 30 cells; the three held-out cell types are never in the pool) and emits 250 of its real cells. 1-NN (bulk) emits the mean of that cell type. The Data ceiling emits 250 real cells of the fate itself, drawn from the processed atlas of stage E8.25. The paper uses three passes for 1-NN and the Data ceiling and the first pass for the other two rows.

```bash
for R in "" r0 r1; do DEVO_REP=$R python pipeline/baselines/inference/gen_baseline_t7.py; done
```

- **Inputs:** the source zarrs named in [`pipeline/embryo/scoring/t7/ladder_config.py`](../pipeline/embryo/scoring/t7/ladder_config.py) (written on the page of [Task 7](2_17_steering.md)); processed atlas of the source stages and of E8.25; `work/embryo/datasets/GPT_embeddings_growth_factor.tsv`
- **Outputs:** `work/baselines/predictions/1nn_sc/t7/pred_1nn[_r0|_r1]_<config>_<fate>.npy` (126 files); `1nn_bulk/t7/pred_1nnbulk_<config>_<fate>.npy` (42); `data_ceiling/t7/pred_dataceil[_r0|_r1]_<config>_<fate>.npy` (102); `copy/t7/pred_copy_source_<config>_<fate>.npy` (42); each 250 cells x 1,925 genes
- **Scripts:** [`pipeline/baselines/inference/gen_baseline_t7.py`](../pipeline/baselines/inference/gen_baseline_t7.py)
- **Resources:** CPU, below 4 GB, about 10 s per pass

## Notes

Rows, tags and folders of Tasks 1, 2, 5, 6 and of the rollout (mouse tag / zebrafish tag):

| Row of the benchmark | Tag | Folder under `work/baselines/predictions/` | Written in |
|---|---|---|---|
| Copy | `copyexact` / `copyexact_zebra` | `copy` | step 2 |
| Copy, rollout | `copyroll` (links `copyroll_rollout`, `copyroll_zebra_rollout`) | `copy` | step 2, links in step 1 |
| Resample, per cell type | `resamplectfulln2500_<species>` | `resample` | step 3 |
| Resample, population | `copy_source_alltime_hoct` / `copy_source` | `resample` | step 2 of [Linear sc and Linear bulk](2_08_baselines_linear.md) |
| 1-NN (cell retrieval), per cell type | `1nn_sc_ct_<species>` | `1nn_sc` | step 4 |
| 1-NN (cell retrieval), population | `1nn_sc_pop_<species>` | `1nn_sc` | step 4 |
| Data ceiling | `dataceil_<species>` | `data_ceiling` | step 5 |
| Mean (bulk) | `mean_bulk_{ct,pop}_hoct` / `mean_bulk_{ct,pop}_zebra` | `mean_bulk` | step 6 |
| 1-NN (bulk) | `1nn_bulk_{ct,pop}_hoct` / `1nn_bulk_{ct,pop}_zebra` | `1nn_bulk` | step 6 |

- The generators also accept options that the paper does not use: `POOL=zarr` and `NCELLS=0` in step 3, `N_EMIT=0` in steps 4 and 5, and `T7_1NN_POOL=e80` in step 8 (a retrieval pool that is fixed at E8.0). The draw `_r2` is written and is not read by the tables.
- Four rows of Tasks 3 and 4 have no generator. The scorer of [Tasks 3 and 4](2_14_celltype_specificity_scores.md) computes them from the real pseudobulk and from the seed cells: Copy (E13.5 equals the seed at E12.5), Mean (mean of the real stages E9.5 to E12.5), 1-NN (bulk) (mean of all real E12.5 cells of the type) and Linear bulk. It reads the two files of step 7 for the Resample and Data ceiling rows.
- In step 8 one random generator serves a whole pass (`default_rng(0)` for the first pass, `default_rng(1000 + r)` for `DEVO_REP=r<r>`), and 1-NN and the Data ceiling draw from it in loop order. A draw is therefore obtained again only by a complete pass. The script reads `ladder_config.py` from the folder named by `BL_T7_CODE` (default `pipeline/embryo/scoring/t7`).
<!-- nav -->
[Contents](README.md) | Previous: [Expression change at held-out stages, one-step and rollout (Tasks 1 and 2)](2_06_expression_change_scores.md) | Next: [Comparison methods: Linear sc and Linear bulk](2_08_baselines_linear.md)
