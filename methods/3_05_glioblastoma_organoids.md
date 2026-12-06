<!-- nav -->
[Contents](README.md) | Previous: [Organoid benchmark: scores, accuracy panels and cell-type composition](3_04_organoid_benchmark_scores_and_composition.md) | Next: [Mouse cortex atlas of ASD mutants: cells, trajectories and condition tables](3_06_asd_mouse_cortex_data.md)
# Glioblastoma organoids: prediction from diseased starting cells

**Results section:** Development and its diversion by disease in human organoids  
**Paragraph of the main text:** "We next asked whether transitions learned from healthy development remain accurate when the starting cells are diseased ..."; "Tumor-associated programs illustrate this divergence ..."  
**Figures:** 3C, 3D

The question is whether a model of healthy development stays accurate when the starting cells are tumor cells. The test
uses the glioblastoma organoids of Jacob et al. 2019 in the disease atlas: the patients 8165C, 8165PV and 8167 have a week-2
and a week-24 sample (culture days 14 and 168; registered as `gbm_<patient>` in `modules/organoid_common.py`). The parental
tumor sample is not used. The inputs are the processed atlas files and the trajectory zarrs of
[organoid atlases and trajectories](3_01_organoid_atlases_and_trajectories.md) and the gene-space embryo model. Steps 1 to 3
find the genes that change over culture time in all three patients. Step 4 trains the organoid model on healthy brain
organoids only. Steps 5 to 7 write the Devo prediction and the Copy and Linear predictions for each patient. Step 8 scores
them and step 9 draws Figure 3C. Step 10 computes the levels of the tumor programs and step 11 draws Figure 3D. Every loader
converts the disease atlas to the model scale (see [data and software](3_00_data_and_software.md)).

## Step 1. Write the cell table of the disease atlas

The script reads the cell annotation of the processed disease atlas. It sets the labels `control` and `nan` of the column
`disease` to `healthy`, keeps this label as `disease2`, writes the display name of the disease to `disease`, adds the
constant conditioning columns (`stage`, `drug`, `species`, `growth_factor` = `annot_level_2_plus`) and writes one CSV file.

```bash
python pipeline/organoid_disease/data_prep/prep_disease_atlas_meta.py
```

- **Inputs:** `$DEVO_PAPER_WORK/organoid_disease/atlases/disease_atlas_processed.h5ad` (step 1 of
  [organoid atlases and trajectories](3_01_organoid_atlases_and_trajectories.md))
- **Outputs:** `$DEVO_PAPER_WORK/organoid_disease/atlases/disease_atlas_meta.csv` (409,277 cells, 24 columns)
- **Scripts:** [`pipeline/organoid_disease/data_prep/prep_disease_atlas_meta.py`](../pipeline/organoid_disease/data_prep/prep_disease_atlas_meta.py)
- **Resources:** 1 CPU, 0.5 GB, 7 s.

## Step 2. Sum pseudobulk counts per replicate

The downloaded disease atlas has no count layer. The script recovers the counts of a cell as expm1(x) divided by the
smallest positive expm1(x) of the cell (exact when the smallest positive count of the cell is 1). It sums them per
(publication, sample, arm, cell type) and per (publication, sample, arm) with the cell type `ALL`, and rounds the sums. A
sample is a donor; for Li et al. 2023 it is a 10x lane. Empty cells are dropped. Cells with non-integer recovered values are
kept, and their fraction is printed per study.

```bash
python pipeline/organoid_disease/data_prep/build_disease_pseudobulk.py
```

- **Inputs:** `$DEVO_PAPER_DATA/organoid_disease/hnoca/disease_atlas.h5ad` (14,323 genes); cell table of step 1
- **Outputs:** `$DEVO_PAPER_WORK/organoid_disease/disease/disease_pseudobulk.h5ad` (5,330 groups, 14,323 genes)
- **Scripts:** [`pipeline/organoid_disease/data_prep/build_disease_pseudobulk.py`](../pipeline/organoid_disease/data_prep/build_disease_pseudobulk.py),
  [`pipeline/organoid_disease/modules/disease_common.py`](../pipeline/organoid_disease/modules/disease_common.py)
- **Resources:** 1 CPU, 5.2 GB, 1 min 32 s.

## Step 3. Find the genes that change over culture time in all three patients

The script takes the six `ALL` pseudobulk samples of the three patients (week 2 and week 24) and runs DESeq2 (pydeseq2) with
the design `~patient + time` and the contrast week 24 against week 2. Genes with fewer than 10 counts in total or with a zero
count in more than half of the samples are not tested. 13,479 genes are tested; 113 have adjusted P < 0.05, and 61 of them
are panel genes. These 61 genes are the "consistent" genes of Figure 3C.

```bash
python pipeline/organoid_disease/scoring/gbm_time_deseq.py
```

- **Inputs:** pseudobulk file of step 2
- **Outputs:** `$DEVO_PAPER_WORK/organoid_disease/disease/deseq_results/Glioblastoma_time__ALL.csv` (columns baseMean,
  log2FoldChange, lfcSE, stat, pvalue, padj, in_panel)
- **Scripts:** [`pipeline/organoid_disease/scoring/gbm_time_deseq.py`](../pipeline/organoid_disease/scoring/gbm_time_deseq.py),
  [`pipeline/organoid_disease/modules/deseq_util.py`](../pipeline/organoid_disease/modules/deseq_util.py)
- **Resources:** 8 CPUs, 0.7 GB, 13 s.

## Step 4. Train the organoid model on healthy brain organoids

The gene-space embryo model `v2u_hoct_symdrop_s<seed>` (step 30,000) is trained further on healthy brain organoids up to
step 40,000 (seeds 42, 1, 2; learning rate 1e-5, batch size 128, arm `symdrop`, flow matching, source conditioning
`isolated`). The data option `organoid_allstudy` mixes the trajectory zarrs of 15 brain studies (the 17 brain studies
without `brain_xia` and `brain_tru`, which `DEVO_ALLSTUDY_HOLDOUT` keeps aside) at a total weight of 0.80, with weights
proportional to the number of days of the study, and the embryo zarrs of human, mouse and zebrafish (0.0667, 0.0667,
0.0666). The launcher also sets `DEVO_PAIR_SAMPLER=full` and `DEVO_BACKWARD_FRAC=0.25`. No tumor cell is used.

```bash
SEED=42 bash pipeline/organoid_disease/training/run_allstudy_train.sh       # also SEED=1 and SEED=2
```

- **Inputs:** `$DEVO_PAPER_WORK/embryo/checkpoints/v2u_hoct_symdrop_s<seed>/model_step030000.pt`; trajectory zarrs of the 15
  brain studies (step 3 of [organoid atlases and trajectories](3_01_organoid_atlases_and_trajectories.md)); the embryo
  training zarrs
- **Outputs:** `$DEVO_PAPER_WORK/organoid_disease/checkpoints/v2u_hoct_symdrop_s<seed>_orgA_allstudy15/model_step040000.pt`
- **Scripts:** [`pipeline/organoid_disease/training/run_allstudy_train.sh`](../pipeline/organoid_disease/training/run_allstudy_train.sh),
  [`run_ft_chain.sh`](../pipeline/organoid_disease/training/run_ft_chain.sh),
  [`train_organoid_arm.sh`](../pipeline/organoid_disease/training/train_organoid_arm.sh),
  [`train_otv4_ar_organoid.py`](../pipeline/organoid_disease/training/train_otv4_ar_organoid.py)
- **Resources:** 1 GPU (80 GB card), 79 GB peak memory, 10 min for the 10,000 steps.

## Step 5. Cache the real cells of the healthy studies and of the patients

The launcher builds the cache of real cells (basis `all`, as step 1 of
[comparison methods](3_03_organoid_benchmark_comparison_methods.md)) for the 17 healthy brain organoid studies and the four
glioblastoma patients of the registry. Per (study, day) the cache holds the mean expression of all cells (`pop`) and of each
cell type with at least 30 cells (`pb`). A day that exists is not built again.

```bash
bash pipeline/organoid_disease/data_prep/gbm_build_organoid_cache.sh
```

- **Inputs:** HNOCA atlas files and the processed disease atlas, through `modules/organoid_common.py`
- **Outputs:** `$DEVO_PAPER_WORK/organoid_disease/organoid_score_cache/<study>_d<day>_all_<hash>.npz`
- **Scripts:** [`pipeline/organoid_disease/data_prep/gbm_build_organoid_cache.sh`](../pipeline/organoid_disease/data_prep/gbm_build_organoid_cache.sh),
  [`pipeline/organoid_disease/modules/organoid_cache.py`](../pipeline/organoid_disease/modules/organoid_cache.py)
- **Resources:** per study less than 1 min and at most 4.7 GB.

## Step 6. Predict the late sample of each patient with Devo

The launcher derives the pair (day 14, day 168) of the patient, passes it as `DEVO_ORG_PAIRS_EXPLICIT`, and loads the three
checkpoints of step 4 into one model in turn. The evaluation zarr of the pair holds 2,500 cells drawn from all week-2 cells
of the patient. The model receives these cells with the healthy condition and generates one cell per source cell (flow
matching, 100 sampling steps, sampler seed 0). Environment: `DEVO_NO_CLIP_GEN=1 DEVO_ORG_REAL_BASIS=all
DEVO_SRC_MIN_CELLS=30`. The prediction tag is `d1_ast`.

```bash
PAT=gbm_8165C bash pipeline/organoid_disease/inference/run_d1_jacob.sh      # also gbm_8165PV and gbm_8167
```

- **Inputs:** checkpoints of step 4; processed disease atlas
- **Outputs:** `$DEVO_PAPER_WORK/organoid_disease/gbm/preds/pred_d1_ast_<PAT>_s<seed>_1s_<PAT>_d14_d168_unknown.npy` (2,500 x 1,925)
- **Scripts:** [`pipeline/organoid_disease/inference/run_d1_jacob.sh`](../pipeline/organoid_disease/inference/run_d1_jacob.sh),
  [`pipeline/organoid_disease/inference/organoid_infer_multi.py`](../pipeline/organoid_disease/inference/organoid_infer_multi.py),
  [`pipeline/organoid_disease/inference/organoid_infer.py`](../pipeline/organoid_disease/inference/organoid_infer.py),
  [`pipeline/organoid_disease/modules/organoid_make_testzarr.py`](../pipeline/organoid_disease/modules/organoid_make_testzarr.py);
  the sampler is `run_one_pair` of [`pipeline/embryo/inference/run_inference.py`](../pipeline/embryo/inference/run_inference.py)
- **Resources:** 1 GPU, 6.2 GB, 2 min per patient.

## Step 7. Write the Copy and Linear predictions of each patient

Copy is the source cells of the evaluation zarr of step 6 on the model scale. Linear adds a per-gene slope times the
interval (154 days) to the same cells. The slope is fitted on the cache of the 15 training studies of step 4 (83
study-days), with the culture day as regressor. Three fits are run: `global` (least-squares slope over all days; tag
`dtlin`), `thr15` (mean velocity of adjacent-day pairs with both endpoints within 15 days of the endpoints of the target;
tag `dtlinthr15`) and `tgt15` (pairs with an endpoint within 15 days of the target day; tag `dtlintgt15`). For the interval
day 14 to day 168 no pair satisfies `thr15`, so that fit uses the global fit. Each fit writes an emission per cell type
(`ct`) and a population emission (`pop`); the tables use `pop`.

```bash
for PAT in gbm_8165C gbm_8165PV gbm_8167; do for FIT in global thr15 tgt15; do
  PAT=$PAT FIT=$FIT bash pipeline/organoid_disease/inference/run_d1_base2.sh
done; done
```

- **Inputs:** cache of step 5; evaluation zarr of the patient
- **Outputs:** in `$DEVO_PAPER_WORK/organoid_disease/gbm/preds/`: `pred_copy_<PAT>_d14_d168_unknown.npy`,
  `pred_dtlin{,thr15,tgt15}{ct,pop}_<PAT>_d14_d168_unknown.npy`
- **Scripts:** [`pipeline/organoid_disease/inference/run_d1_base2.sh`](../pipeline/organoid_disease/inference/run_d1_base2.sh),
  [`pipeline/organoid_disease/inference/gbm_organoid_baselines.py`](../pipeline/organoid_disease/inference/gbm_organoid_baselines.py)
- **Resources:** 4 CPUs, 3.2 GB, 1 min 51 s for all 9 runs.

## Step 8. Score the predicted change against the real change

Per patient, the real change is the population mean at day 168 minus day 14 (cache of step 5). The predicted change of Devo
is the mean over the three seeds of (mean of the generated cells minus mean of the source cells); the change of each linear
variant is computed in the same way. Gene sets: the 50 genes with the largest absolute rank-sum statistic between the
week-24 and the week-2 cells of the patient; all genes with Benjamini-Hochberg q < 0.05 in that test; the consistent genes
of step 3; all panel genes. For each set, `gbm_scores.csv` holds Pearson r, cosine and sign agreement of Devo and of the
three linear variants. `gbm_specific.csv` counts the genes whose significant real change (absolute value at least 0.15) has
the sign opposite to the linear trend, and the fraction of them with the correct sign under Devo.

```bash
python pipeline/organoid_disease/scoring/gbm_scores.py
cp $DEVO_PAPER_WORK/organoid_disease/gbm/tables/{gbm_scores.csv,gbm_specific.csv} source_data/organoid_disease/
```

- **Inputs:** outputs of steps 3, 5, 6 and 7; the processed disease atlas
- **Outputs:** `$DEVO_PAPER_WORK/organoid_disease/gbm/tables/gbm_scores.csv`, `gbm_specific.csv`, `gbm_specific_genes.csv`;
  copies of the first two in `source_data/organoid_disease/`
- **Scripts:** [`pipeline/organoid_disease/scoring/gbm_scores.py`](../pipeline/organoid_disease/scoring/gbm_scores.py)
- **Resources:** 1 CPU, 4.7 GB, 18 s.

## Step 9. Draw Figure 3C

Figure 3C shows the Pearson r between the predicted and the real change in expression from week 2 to week 24, over the 61
consistent genes, for Devo and Linear. One dot is one patient (n = 3); the bar is the mean, the error bar is the s.e.m., and
a line joins the same patient. The output file has three axes and Figure 3C is the middle one. The left axes show the same
r over the top-50 genes of each patient; the right axes show the share of genes with the correct direction among the genes
whose real change is opposite to the healthy trend. The script draws the linear variant with the highest mean r on the
top-50 genes of each patient, which is the fit on all training days (`dtlinpop`).

![Figure 3C](img/Figure3/fig3c_gbm_devo_vs_linear.png)

```bash
python code/organoid_disease/plot_fig3c_gbm.py
```

- **Inputs:** `source_data/organoid_disease/gbm_scores.csv`, `source_data/organoid_disease/gbm_specific.csv`
- **Outputs:** `panels/Figure3/fig3c_gbm_devo_vs_linear.pdf`
- **Scripts:** [`code/organoid_disease/plot_fig3c_gbm.py`](../code/organoid_disease/plot_fig3c_gbm.py)

## Step 10. Compute the levels of the tumor programs

The programs are the meta-modules of Neftel et al. 2019 (`configs/neftel2019/`, column `SYMBOL`), restricted to the panel
genes; cycling is G1/S and G2/M together. The level of a program in a sample is the mean over its genes of the mean log
expression of the sample. The script reads the population means of the healthy samples (eight brain studies; 10 samples at
days 10 to 21, 7 samples at days 147 to 192) and of the patients from the cache, and the predictions of steps 6 and 7
(Linear = `dtlinpop`). It writes one row per (program, group, sample): the level in each healthy sample and in the week-2
cells of each patient, and the change of the level from week 2 for real, Devo and Linear.

```bash
python pipeline/organoid_disease/scoring/gbm_state_levels.py
cp $DEVO_PAPER_WORK/organoid_disease/gbm/tables/gbm_state_levels_per_sample.csv source_data/organoid_disease/
```

- **Inputs:** outputs of steps 5, 6 and 7; the gene lists
  [`NEFTEL_AC_2019.tsv`](../pipeline/organoid_disease/configs/neftel2019/NEFTEL_AC_2019.tsv) and the 7 other files of
  `pipeline/organoid_disease/configs/neftel2019/`
- **Outputs:** `$DEVO_PAPER_WORK/organoid_disease/gbm/tables/gbm_state_levels_per_sample.csv` (174 rows),
  `gbm_state_levels.csv` (means per program), `gbm_states.csv` (change per program and patient); copy of the first in
  `source_data/organoid_disease/`
- **Scripts:** [`pipeline/organoid_disease/scoring/gbm_state_levels.py`](../pipeline/organoid_disease/scoring/gbm_state_levels.py)
- **Resources:** 1 CPU, 0.4 GB, 3 s.

## Step 11. Draw Figure 3D

Figure 3D shows the level of three tumor programs early and late in culture: cycling (51 genes), MES1 (27 genes) and AC-like
(18 genes). Each axes shows healthy organoids, the real tumor cells of the three patients (week 2 and week 24), Devo and
Linear. The tumor lines start at the real week-2 level. Error bars are the s.e.m. over the three patients or over the
healthy samples. The output file has six axes; Figure 3D is the first row.

![Figure 3D](img/Figure3/fig3d_gbm_states.png)

```bash
python code/organoid_disease/plot_fig3d_gbm_states.py
```

- **Inputs:** `source_data/organoid_disease/gbm_state_levels_per_sample.csv` (groups `healthy_early`, `healthy_late`,
  `tumour_wk2`, `tumour_change_real`, `tumour_change_devo`, `tumour_change_linear`)
- **Outputs:** `panels/Figure3/fig3d_gbm_states.pdf`, `fig3d_gbm_state_levels.csv`
- **Scripts:** [`code/organoid_disease/plot_fig3d_gbm_states.py`](../code/organoid_disease/plot_fig3d_gbm_states.py)

## Notes

- Steps 4 and 6 need a GPU.
- The glioblastoma organoids are not in the HNOCA atlas, so no organoid model of this repository is trained on them.
- The registry also holds the patient `gbm_8036` (days 14 and 56). It has no week-24 sample and is not part of the tables.
<!-- nav -->
[Contents](README.md) | Previous: [Organoid benchmark: scores, accuracy panels and cell-type composition](3_04_organoid_benchmark_scores_and_composition.md) | Next: [Mouse cortex atlas of ASD mutants: cells, trajectories and condition tables](3_06_asd_mouse_cortex_data.md)
