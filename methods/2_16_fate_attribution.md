<!-- nav -->
[Contents](README.md) | Previous: [Cell-type transitions (Tasks 5 and 6) and transition diagrams](2_15_celltype_transitions.md) | Next: [Steering toward a specified fate (Task 7)](2_17_steering.md)
# Attribution of predicted fates to the genes of the source cell

**Results section:** Devo iterates and steers cell-state transitions across embryogenesis  
**Paragraph of the main text:** "We then asked which genes of a source cell the model uses when it routes cells between fates ..."  
**Figures:** S6A, S6B, S6C, S6D

When Devo predicts the next state of a progenitor that can take two fates, which genes of the progenitor move the prediction toward one fate? This page answers the question for four progenitor populations of the mouse embryo (primitive streak at E7.25, caudal epiblast at E8.0, neural crest, splanchnic mesoderm at E8.0) with the deployed model of [Embryo model: training](2_04_embryo_training.md) and the trajectories of [Embryo atlases: optimal-transport trajectories](2_02_embryo_ot_trajectories.md) (step 2). The target cell type is `unknown` in all runs, so the fate is not given to the model. Step 1 attributes the predicted fate to the genes of each source cell with Integrated Gradients. Step 2 changes single genes in the input and measures the shift of the predicted fate. Step 3 assembles the tables of the figure, with a comparison against known regulators. Step 4 is the Gene Ontology test that the main text cites. Step 5 draws Figure S6.

## Step 1. Attribute the predicted fate with Integrated Gradients

For one branch point and one seed of the deployed model, `fate_ig.py` takes the unique source cells of the source cell type from the trajectory zarr store. For each cell it computes the fate bias: the fraction of its descendants in the trajectories that take fate A and not fate B. It defines a fate score from the genes that differ between the real cells of the two fates (standardised mean difference of at least 0.5 in absolute value). The prediction is one step of the model from a fixed Gaussian start per cell, with 20 Euler steps. The predicted fate score is attributed to the genes of the source cell by Integrated Gradients with 16 points on the path; the baseline is the mean source cell. The launcher runs 5 branches and 3 seeds with 600 cells per run (`IG_N=600`).

```bash
export DEVO_PKG=/path/to/devo
bash pipeline/embryo/inference/run_fate_attribution.sh ig
```

- **Inputs:** `$DEVO_PAPER_WORK/embryo/checkpoints/v2u_hoct_symdrop_latae200r5_s{42,1,2}/model_step030000.pt`; `$DEVO_PAPER_WORK/embryo/zarr/devo_mouse_ot_alltime_data.zarr`; the stage tables in `$DEVO_PAPER_WORK/embryo/datasets/`
- **Outputs:** `$DEVO_PAPER_WORK/embryo/scores/s6/fate/<branch>/genes_s<seed>.csv` (per gene: attribution, signed attribution, real priming, standardised mean difference), `summary_s<seed>.json`, `ig_s<seed>.npz` (per cell)
- **Scripts:** [`pipeline/embryo/inference/run_fate_attribution.sh`](../pipeline/embryo/inference/run_fate_attribution.sh), [`pipeline/embryo/inference/fate_ig.py`](../pipeline/embryo/inference/fate_ig.py), [`pipeline/organoid_disease/modules/disease_common.py`](../pipeline/organoid_disease/modules/disease_common.py) (model construction, shared with section 3)
- **Resources:** 1 GPU, 8 CPUs, peak memory 44.6 GB, 10 min 20 s for the 15 runs

## Step 2. Change single genes and measure the shift of the predicted fate

On the cells and the noise of step 1, `fate_perturb.py` raises or lowers one gene by 1 s.d. (s.d. over the source cells of the branch) and reports the shift of the predicted fate score as a fraction of the real gap between the two fates. The changed gene is removed from the fate score, so that a gene cannot move the score because it is a fate marker itself. Gene sets: the 10 genes with the largest attribution (mean of the three seeds) that are not in the fate score, the 10 top genes of the fate score, and 30 random genes with matched expression as a control (`PK=10`, `PR=30`). A combined change of all top genes toward each fate is also written.

```bash
bash pipeline/embryo/inference/run_fate_attribution.sh perturb      # 4 branches x 3 seeds; needs step 1 of all seeds
```

- **Inputs:** the outputs of step 1 of the three seeds; checkpoint, zarr store and tables as in step 1
- **Outputs:** `$DEVO_PAPER_WORK/embryo/scores/s6/fate/<branch>/perturb_s<seed>.csv`, `perturb_comb_s<seed>.json`
- **Scripts:** [`pipeline/embryo/inference/fate_perturb.py`](../pipeline/embryo/inference/fate_perturb.py), [`pipeline/embryo/inference/run_fate_attribution.sh`](../pipeline/embryo/inference/run_fate_attribution.sh)
- **Resources:** 1 GPU, 8 CPUs, peak memory 31.8 GB, 11 min 26 s for the 12 runs

## Step 3. Assemble the tables of Figure S6

The script adds the mouse symbol to the gene tables of step 1. It builds the table of known regulators: for each regulator of a branch, the direction from the literature, the real priming (Spearman correlation of the expression in the source cells with the fate bias), the signed attribution of Devo scaled by the largest attribution of the branch, the rank of the attribution among the 1,925 genes, and a call (`weak` if the scaled attribution is below 0.05 in absolute value, `agree` if its sign equals the literature direction, otherwise `opposite`). Attribution and priming are means of the three seeds. The list of regulators with its references is in the script. The raw files of the branch `ps7.25` are copied for panels A to C.

```bash
python pipeline/embryo/scoring/s6/build_fate_tables.py
```

- **Inputs:** `$DEVO_PAPER_WORK/embryo/scores/s6/fate/<branch>/genes_s{42,1,2}.csv`; `fate/ps7.25/{ig,perturb}_s{42,1,2}.*`; [`pipeline/embryo/configs_eval/panel_human_mouse.tsv`](../pipeline/embryo/configs_eval/panel_human_mouse.tsv)
- **Outputs:** `$DEVO_PAPER_WORK/embryo/scores/s6/tables/`: `fate_<branch>_genes_s<seed>.csv` (12 files), `fate_literature_check.csv`, `raw_ps7.25/` (6 files); copies in `source_data/embryo/fate_attribution/`
- **Scripts:** [`pipeline/embryo/scoring/s6/build_fate_tables.py`](../pipeline/embryo/scoring/s6/build_fate_tables.py), [`pipeline/embryo/scoring/s6/mouse_names.py`](../pipeline/embryo/scoring/s6/mouse_names.py)

## Step 4. Test Gene Ontology terms on the signed attribution

For each branch, the signed attribution per gene is averaged over the three seeds. For every term of `GO_Biological_Process_2023` that matches a list of developmental keywords and holds at least 5 genes of the panel, a two-sided Mann-Whitney test compares the signed attribution of the genes of the term with that of all other panel genes. The FDR is computed within each branch.

```bash
python pipeline/embryo/scoring/s6/fate_go_check.py
```

- **Inputs:** `$DEVO_PAPER_WORK/embryo/scores/s6/fate/<branch>/genes_s{42,1,2}.csv`; `$DEVO_PAPER_DATA/genesets/GO_Biological_Process_2023.gmt` (or the path in `GO_GMT`)
- **Outputs:** `$DEVO_PAPER_WORK/embryo/scores/s6/tables/fate_go_signed_ig_check.csv` (one row per branch and term; this table has no copy in `source_data/`)
- **Scripts:** [`pipeline/embryo/scoring/s6/fate_go_check.py`](../pipeline/embryo/scoring/s6/fate_go_check.py)

## Step 5. Draw Figure S6

One script draws the four panels.

Panel A: histogram of the fate bias of 600 primitive streak cells at E7.25 (fraction of descendants that become rostral neuroectoderm and not nascent mesoderm), with three groups: mesoderm-biased (bias at most 0.2), mixed, and neuroectoderm-biased (bias at least 0.8).

![Figure S6A](img/FigureS6/S6A_fate_bias.png)

Panel B: for seven regulators, the mean real expression of each group minus the mean of all 600 cells, in units of the s.d. of the gene.

![Figure S6B](img/FigureS6/S6B_expression.png)

Panel C: shift of the predicted fate after raising a gene by 1 s.d. minus the shift after lowering it, in percent of the difference between the two fates. Bars are means of three seeds, error bars are the s.e.m., and dots are seeds. The gray band is the median absolute value for random genes.

![Figure S6C](img/FigureS6/S6C_perturbation.png)

Panel D: 28 known regulators in the four populations. Columns: direction in the literature; standardised mean difference between real cells of the two fates; correlation of the gene with the fate bias of the source cells; attribution by Devo relative to the largest attribution of the population. An asterisk marks a gene that is outside the gene set of the fate score. The marker at the right is the call of step 3.

![Figure S6D](img/FigureS6/S6D_known_regulators.png)

```bash
python code/embryo/plot_figS6_fate_attribution.py
```

- **Inputs:** `source_data/embryo/fate_attribution/` (`raw_ps7.25/ig_s{42,1,2}.npz`, `raw_ps7.25/perturb_s{42,1,2}.csv`, `fate_literature_check.csv`, `fate_<population>_genes_s{42,1,2}.csv`); `source_data/embryo/gene_panel_1925.txt`
- **Outputs:** `panels/FigureS6/S6A_fate_bias.pdf`, `S6B_expression.pdf`, `S6C_perturbation.pdf`, `S6D_known_regulators.pdf`, `S6_plotted_values.csv`
- **Scripts:** [`code/embryo/plot_figS6_fate_attribution.py`](../code/embryo/plot_figS6_fate_attribution.py), [`code/embryo/pdf_images_to_rgb.py`](../code/embryo/pdf_images_to_rgb.py) (needs PyMuPDF)

## Notes

- Steps 1 and 2 need a GPU. The two scripts set every `DEVO_*` variable themselves (u only, stage tables of all time points); the checkpoint and the latent variables come from the registry.
- The launcher of step 1 also computes a fifth branch, `icm3.5`. It has no run in step 2 and is not part of Figure S6.
<!-- nav -->
[Contents](README.md) | Previous: [Cell-type transitions (Tasks 5 and 6) and transition diagrams](2_15_celltype_transitions.md) | Next: [Steering toward a specified fate (Task 7)](2_17_steering.md)
