<!-- nav -->
[Contents](README.md) | Previous: [Mouse brain aging: accuracy of the predicted change and single genes](5_03_aging_change_accuracy_single_genes.md) | Next: [Mouse brain aging: regional rate of aging](5_05_aging_regional_rate.md)
# Mouse brain aging: effect of the microenvironment and its attribution

**Results section:** Devo predicts region-dependent aging of the mouse brain  
**Paragraph of the main text:** "To ask how the microenvironment improves these predictions ..."; "We next asked which genes of the microenvironment the model uses ..."  
**Figures:** 5H, 5I, 5J, S15A, S15B, S15C, S15D, S15E

This page asks how Devo spatial uses the microenvironment of a cell. First, each cell receives the microenvironment of another
cell, and the change of the prediction error is measured. Second, the predicted aging of each cell is attributed to the genes of
its microenvironment by Integrated Gradients. The inputs are the `ot50` model of Devo spatial and the age genes (steps 1 and 2 of
[training, rollout and choice of the pairing rule](5_02_aging_training_rollout_pairing_rule.md)) and the accuracy table of
[accuracy of the predicted change and single genes](5_03_aging_change_accuracy_single_genes.md) (step 3 there). Step 1 runs the
model. Steps 2 to 4 compute the tests and the tables, and step 5 draws Figures 5H to 5J. Steps 6 to 8 add the tables and panels
of Figures S15A to S15D. Steps 9 and 10 ask whether the neighbours of a cell identify its brain region (Figure S15E).

## Step 1. Predict with substituted microenvironments and compute Integrated Gradients

The script samples at most 60 cells per group (groups with at least 50 paired cells, seed 0) from the first transition of the two
long rollouts (7 to 11 and 57 to 61). The first call predicts each cell with its own microenvironment and with a typical
microenvironment of its cell type (mean over training cells of that type in training sections of at most 10 months). It then
computes Integrated Gradients (24 midpoints) of an age score with respect to the microenvironment input, through the whole
sampler (Heun, 10 steps, fixed start noise with seed 1003, fp32). The age score is the mean over the 50 age genes of sign x
prediction / SD. The second call (`NIG_PERM=1`) predicts each cell with the microenvironment of another sampled cell of the same
cell type, and of the same cell type and region (5 draws each, seed 11).

```bash
NIG_GPU=0 python pipeline/aging/inference/150_niche_ig.py aging
NIG_GPU=0 NIG_PERM=1 python pipeline/aging/inference/150_niche_ig.py aging
```

- **Inputs:** `$DEVO_PAPER_WORK/aging/datasets/aging_h5ct_fwd/`; `$DEVO_PAPER_WORK/aging/aging_h5ct_latent_sp_ot50/model_0.9999.pt`; `$DEVO_PAPER_WORK/aging/results/aging_rollout_h5ct/age_gene_ranking.csv`; `$DEVO_PKG/datasets/Bio-Medical-Llama-3-8B_embeddings_*.tsv`
- **Outputs:** `$DEVO_PAPER_WORK/aging/results/niche_ig/aging/{ig.pkl,ig_perm.pkl}`
- **Scripts:** [`pipeline/aging/inference/150_niche_ig.py`](../pipeline/aging/inference/150_niche_ig.py)
- **Resources:** 1 GPU

## Step 2. Test the gain of the own microenvironment and compute the regional eta squared

Per cell, the script computes the squared error to the real target with the own microenvironment, with a substituted one (mean
over the 5 draws) and with the typical one. Per group and pooled over all cells, the gain is the relative error reduction
1 - SSE(own) / SSE(other). It is tested by a one-sided Wilcoxon signed-rank test over cells, with Benjamini-Hochberg correction
over groups. The script also computes, for every gene of the microenvironment, the share of its variance that the brain region
explains (eta squared; 40,000 cells of the training mice 53, 1, 61 and 11, seed 0).

```bash
python pipeline/aging/scoring/151_niche_ig_report.py aging
```

- **Inputs:** `$DEVO_PAPER_WORK/aging/results/niche_ig/aging/{ig.pkl,ig_perm.pkl}` (step 1); `$DEVO_PAPER_WORK/aging/datasets/aging_h5ct_fwd/{X.npy,nbr_idx48.npy,meta.parquet}`; `$DEVO_PAPER_WORK/aging/tables/aging/b_group_dpcc.csv`
- **Outputs:** `$DEVO_PAPER_WORK/aging/results/niche_ig/aging/{own_niche_tests.csv,region_eta2.csv}` (copies in `source_data/aging/`) and `own_niche_pergene.csv`, `top_niche_genes_score.csv`, `self_vs_cross.csv`, `own_niche_vs_figure_gap.csv`
- **Scripts:** [`pipeline/aging/scoring/151_niche_ig_report.py`](../pipeline/aging/scoring/151_niche_ig_report.py)

## Step 3. Summarise the gain and the attributions per cell type

Per cell type, pooled over both start mice, the script computes the gain of the own microenvironment over that of another cell of
the same type, and over that of another cell of the same type and region (one-sided Wilcoxon signed-rank test over cells,
Benjamini-Hochberg over cell types). It lists the top 10 genes of the microenvironment by their share of the absolute
attribution of the age score. For each of these genes it gives the eta squared of the region within the cell type (at most
15,000 cells of the training mice 53, 1, 61 and 11, regions with at least 30 cells, seed 0) and the region where the gene is
highest.

```bash
python pipeline/aging/scoring/154_niche_ig_celltype.py
```

- **Inputs:** `$DEVO_PAPER_WORK/aging/results/niche_ig/aging/{ig.pkl,ig_perm.pkl}` (step 1); `$DEVO_PAPER_WORK/aging/datasets/aging_h5ct_fwd/{X.npy,nbr_idx48.npy,meta.parquet}`
- **Outputs:** `$DEVO_PAPER_WORK/aging/results/niche_ig/aging/celltype/{celltype_summary.csv,celltype_top_niche_genes.csv}` (copies in `source_data/aging/`) and `celltype_output_genes.csv`
- **Scripts:** [`pipeline/aging/scoring/154_niche_ig_celltype.py`](../pipeline/aging/scoring/154_niche_ig_celltype.py)

## Step 4. Write the tables of Figures 5H to 5J, S15A and S15C

| Table | Contents | Panel |
|---|---|---|
| `a_celltype_gain.csv` | gain of the own microenvironment and q values per cell type (from step 3) | 5H |
| `b_pooled_gain.csv` | gains and P values over all sampled cells | S15A |
| `d_gene_ig_vs_region.csv` | per gene: share of the absolute attribution of the age score, and eta squared of the brain region | S15C |
| `e_celltype_by_gene.csv`, `e_celltype_top3_genes.csv` | signed attribution share per cell type and gene; the top 3 genes of each cell type | 5I |
| `k_gene_region_dotplot.csv` | mean expression and fraction of expressing cells per region and gene (the 40,000 cells of step 2) | 5J |

```bash
python pipeline/aging/scoring/prep_niche_aging.py
```

- **Inputs:** `$DEVO_PAPER_WORK/aging/results/niche_ig/aging/` (steps 1 to 3); `$DEVO_PAPER_WORK/aging/datasets/aging_h5ct_fwd/{X.npy,nbr_idx48.npy,meta.parquet,meta.json}`
- **Outputs:** `$DEVO_PAPER_WORK/aging/tables/supp_niche/` with the tables above (copies in `source_data/aging/`), and `c_top_niche_genes.csv`, `f_gain_vs_figure_gap.csv`, `g_celltype_gain_split.csv`, `h_celltype_region_gain.csv`
- **Scripts:** [`pipeline/aging/scoring/prep_niche_aging.py`](../pipeline/aging/scoring/prep_niche_aging.py)

## Step 5. Draw Figures 5H to 5J

Figure 5H: per cell type, the reduction of the prediction error (%) with the own microenvironment of the cell, against the
microenvironment of another cell of the same type and against that of another cell of the same type and region. Open symbols
have q >= 0.05.

![Figure 5H](img/Figure5/fig5h_celltype_gain.png)

Figure 5I: heat map of the Integrated Gradients attribution (signed, as % of the total absolute attribution of the cell type)
for the 4 cell types with the largest gain in 5H. The top 3 genes of each cell type are boxed and carry their value.

![Figure 5I](img/Figure5/fig5i_top3_genes.png)

Figure 5J: dot plot of the genes of 5I by brain region. The dot size is the fraction of expressing cells. The colour is the mean
expression, scaled per gene to 0 to 1 over the regions.

![Figure 5J](img/Figure5/fig5j_gene_region_dotplot.png)

```bash
python code/aging/draw_fig5_niche.py
```

- **Inputs:** `source_data/aging/{a_celltype_gain.csv,e_celltype_top3_genes.csv,k_gene_region_dotplot.csv}` (step 4)
- **Outputs:** `panels/Figure5/{fig5h_celltype_gain,fig5i_top3_genes,fig5j_gene_region_dotplot}.{svg,pdf,png}`
- **Scripts:** [`code/aging/draw_fig5_niche.py`](../code/aging/draw_fig5_niche.py), [`code/aging/paperstyle.py`](../code/aging/paperstyle.py), [`code/aging/page_style.py`](../code/aging/page_style.py)

## Step 6. Split the microenvironment into neighbour composition and expression within cell types

The level of a gene in the microenvironment can differ between regions because other cell types surround the cell, or because
the neighbours of one type express the gene at another level. For the 40,000 cells of step 2, the first script replaces each of
the 48 neighbours by the mean expression of its cell type (means over 200,000 training cells, seed 1). This is the composition
part; the remainder is the within-type part. Per gene, it reports the share of the variance that each part carries and the eta
squared of the region on each part. A second run of the script of step 4 then adds the table of Figure S15D: the 15 genes with
the largest attribution and the attribution-weighted mean over the 300 genes.

```bash
python pipeline/aging/scoring/155_niche_composition_split.py
python pipeline/aging/scoring/prep_niche_aging.py
```

- **Inputs:** `$DEVO_PAPER_WORK/aging/datasets/aging_h5ct_fwd/{X.npy,nbr_idx48.npy,xy.npy,meta.parquet}`; `$DEVO_PAPER_WORK/aging/tables/supp_niche/d_gene_ig_vs_region.csv` (step 4)
- **Outputs:** `$DEVO_PAPER_WORK/aging/results/niche_ig/aging/composition/niche_gene_composition_split.csv` and `within_part_by_neighbour_type_region.csv`, `glia_own_expression_region_eta2.csv`; `$DEVO_PAPER_WORK/aging/tables/supp_niche/ij_composition_split.csv` (copies of the first and the last in `source_data/aging/`)
- **Scripts:** [`pipeline/aging/scoring/155_niche_composition_split.py`](../pipeline/aging/scoring/155_niche_composition_split.py), [`pipeline/aging/scoring/prep_niche_aging.py`](../pipeline/aging/scoring/prep_niche_aging.py)

## Step 7. Join the gain per cell type with the accuracy of Devo no spatial

Per cell type, the script joins the error reduction by the own microenvironment (step 4) with the accuracy of Devo no spatial:
the section delta-PCC on the 50 age genes (column `age` of `b_group_dpcc.csv`), averaged over the two long rollouts, their final
sections and the regions of the cell type. The accuracy of Devo spatial and the difference are kept. This is the table of
Figure S15B.

```bash
python pipeline/aging/scoring/prep_gain_vs_nospatial.py
```

- **Inputs:** `$DEVO_PAPER_WORK/aging/tables/aging/b_group_dpcc.csv` (step 3 of [accuracy of the predicted change and single genes](5_03_aging_change_accuracy_single_genes.md)); `$DEVO_PAPER_WORK/aging/tables/supp_niche/a_celltype_gain.csv` (step 4)
- **Outputs:** `$DEVO_PAPER_WORK/aging/tables/supp_niche/p_gain_vs_nospatial.csv` (copy in `source_data/aging/`)
- **Scripts:** [`pipeline/aging/scoring/prep_gain_vs_nospatial.py`](../pipeline/aging/scoring/prep_gain_vs_nospatial.py)

## Step 8. Draw Figures S15A to S15D

Figure S15A: bars of the error reduction (%) with the own microenvironment against three reference microenvironments, over all
sampled cells (n = 8,318).

![Figure S15A](img/FigureS15/figS15a_pooled_gain.png)

Figure S15B: the error reduction of each cell type against the accuracy of Devo no spatial for that cell type (15 cell types;
open symbols: q >= 0.05), with the Spearman correlation.

![Figure S15B](img/FigureS15/figS15b_gain_vs_nospatial.png)

Figure S15C: the attribution share of each of the 300 genes against the eta squared of the brain region for that gene, with the
Spearman correlation.

![Figure S15C](img/FigureS15/figS15c_ig_vs_region.png)

Figure S15D: stacked bars of the variance share of the composition part and of the within-type part, for the 15 genes with the
largest attribution and for the attribution-weighted mean over all genes.

![Figure S15D](img/FigureS15/figS15d_composition_split.png)

The same run of the script also writes Figure S15F, which is shown in step 3 of
[regional rate of aging](5_05_aging_regional_rate.md).

```bash
python code/aging/draw_figS15.py
```

- **Inputs:** `source_data/aging/{b_pooled_gain.csv,d_gene_ig_vs_region.csv}` (step 4); `source_data/aging/ij_composition_split.csv` (step 6); `source_data/aging/p_gain_vs_nospatial.csv` (step 7); for Figure S15F the tables named in [regional rate of aging](5_05_aging_regional_rate.md)
- **Outputs:** `panels/FigureS15/{figS15a_pooled_gain,figS15b_gain_vs_nospatial,figS15c_ig_vs_region,figS15d_composition_split,figS15f_region_age_fit}.{svg,pdf,png}`
- **Scripts:** [`code/aging/draw_figS15.py`](../code/aging/draw_figS15.py)

## Step 9. Decode the brain region from a cell and from its neighbours

For each of 8 cell types, the script draws at most 3,000 cells per region (regions with at least 300 cells, all 20 sections,
seed 0). A multinomial logistic regression (C = 0.1, at most 2,000 iterations, standardised features) decodes the region from
three feature sets: `own` (the 300 genes of the cell), `niche` (the mean expression of its 48 nearest cells) and `own+niche`.
The cross-validation has 5 folds grouped by mouse, so the mice of a test fold are never seen in training. The score is the
balanced accuracy; chance is 1 / number of regions. The script reads the expression matrix into memory, computes the neighbour
means with array indexing, and runs the 24 tasks (8 cell types x 3 feature sets, 5 fits each) in parallel processes
(`REGION_JOBS`, default 8). It stops with an error and writes no table if a fit does not converge.

```bash
python pipeline/aging/scoring/region_decoding.py
```

- **Inputs:** `$DEVO_PAPER_WORK/aging/datasets/aging_h5ct_fwd/{X.npy,nbr_idx48.npy,meta.parquet}`
- **Outputs:** `$DEVO_PAPER_WORK/aging/tables/regional/region_decoding.csv` (copy in `source_data/aging/`)
- **Scripts:** [`pipeline/aging/scoring/region_decoding.py`](../pipeline/aging/scoring/region_decoding.py)
- **Resources:** 8 CPU processes, 1 minute 15 seconds, peak memory 6.1 GB

## Step 10. Draw Figure S15E

Grouped bars of the balanced accuracy with which the brain region of a cell is decoded from its own expression, from the mean
expression of its 48 nearest cells, and from both, for eight cell types. Dotted lines mark chance for each cell type.

![Figure S15E](img/FigureS15/figS15e_region_decoding.png)

```bash
python code/aging/draw_figS15e_region_decoding.py
```

- **Inputs:** `source_data/aging/region_decoding.csv` (step 9)
- **Outputs:** `panels/FigureS15/figS15e_region_decoding.{pdf,png}`
- **Scripts:** [`code/aging/draw_figS15e_region_decoding.py`](../code/aging/draw_figS15e_region_decoding.py)

## Notes

- `150_niche_ig.py` and `151_niche_ig_report.py` also accept the argument `lung`. No table of the paper uses that mode.
- `prep_niche_aging.py` runs twice (steps 4 and 6): `155_niche_composition_split.py` reads a table of the first run, and the
  second run reads the output of `155_niche_composition_split.py`.
<!-- nav -->
[Contents](README.md) | Previous: [Mouse brain aging: accuracy of the predicted change and single genes](5_03_aging_change_accuracy_single_genes.md) | Next: [Mouse brain aging: regional rate of aging](5_05_aging_regional_rate.md)
