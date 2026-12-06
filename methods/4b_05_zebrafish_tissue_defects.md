<!-- nav -->
[Contents](README.md) | Previous: [Zebrafish knockout atlas: later stages predicted from early stages](4b_04_zebrafish_later_stages.md) | Next: [Zebrafish knockout atlas: held-out knockouts, held-out stages and the pretrained model](4b_06_zebrafish_heldout_knockouts_and_stages.md)
# Zebrafish knockout atlas: tissue defects of the knockouts

**Results section:** Devo predicts how genetic knockouts alter zebrafish development  
**Paragraph of the main text:** "We then asked whether the predictions reproduce the tissue defects of the knockouts ..."  
**Figures:** 4G, 4H, 4I, S12A to S12F

This page asks whether the predicted cells show the tissue defects that the knockouts are known for: which cell types are
lost, which genes change, and when the loss begins. All panels use the design "later stages from early stages" (test
`7_H4xS2`): the models saw each of five knockouts up to 24 hpf and predict its 36 and 48 hpf stages from control cells at
18 hpf. The inputs are the predictions of
[Zebrafish knockout atlas: training and predictions of Devo, STATE and CellFlow](4b_02_zebrafish_training_and_predictions.md)
(steps 6 to 9), the Devo models of its step 2, and the control PCA and the cell-type classifiers (step 2 of
[the first page](4b_01_zebrafish_atlas_and_designs.md), step 1 of
[the scores page](4b_03_zebrafish_heldout_combinations.md)). Step 1 generates cells at times between the measured stages.
Steps 2 and 3 write the tables per gene and per cell. Steps 4 to 7 draw the panels; two of the files hold panels of Figure 4
and of Figure S12 together. The two example knockouts are tbx16+msgn1 and cdx4+cdx1a at 36 hpf.

## Step 1. Generate a time course with Devo

With the three `lat_sc` models of held-out set H4, the script generates cells from 2,500 control cells at 18 hpf directly to
20, 22, 24, 27, 30, 33 and 36 hpf, for control, tbx16+msgn1 and cdx4+cdx1a. Each time is predicted in a single step. The u
of a time between two measured stages is interpolated linearly in hpf between the u values of the stage table (18 hpf 0.44,
24 hpf 0.50, 36 hpf 0.53). All other settings are those of step 7 of the training and predictions page (same source cells,
100 sampling steps). This step needs one GPU.

```bash
for s in 42 1 2; do SEED=$s bash pipeline/zebrafish/inference/run_devo_tc.sh; done
```

- **Inputs:** `W/runs/output_zs_lat_sc_H4_s<seed>/model_step030000.pt`, `W/data/zscape_1925_lognorm.h5ad`, `W/splits/v3/tests.csv`, `W/data/tables/`, the latent basis of the embryo model
- **Outputs:** `W/predictions_tc/tc_lat_sc_s<seed>_<knockout>_t<hpf>.npy` (63 files)
- **Scripts:** [`pipeline/zebrafish/inference/run_devo_tc.sh`](../pipeline/zebrafish/inference/run_devo_tc.sh), [`pipeline/zebrafish/inference/infer_devo_tc.py`](../pipeline/zebrafish/inference/infer_devo_tc.py), [`pipeline/zebrafish/inference/devo_infer_common.py`](../pipeline/zebrafish/inference/devo_infer_common.py)
- **Resources:** 1 GPU, 8 CPU, 48 GB requested, a few minutes per seed

## Step 2. Write the effects per gene

For every prediction of the test, the script writes the effect (mean of the cells minus the mean of the plate-matched
control cells) of the 50 genes of the knockout-effect score, which are chosen on embryo half A (step 6 of the scores page).
The rows `measured_B` hold the measured effect on half B, on half A and over all embryos. The script also writes a
cell-type composition from a nearest-neighbour assignment; no panel uses it.

```bash
python pipeline/zebrafish/scoring/ct_comp.py 7_H4xS2
```

- **Inputs:** `W/predictions_v3/` and the manifests, `W/embedding/{ctrl_pca.joblib, X_ctrlpca.npy}`, `W/splits/v3/`
- **Outputs:** `W/scores_v3/ct_comp/7_H4xS2_deg.csv` (stored as `source_data/zebrafish/ct_comp_7_H4xS2_deg.csv`), `7_H4xS2_prop.csv`
- **Scripts:** [`pipeline/zebrafish/scoring/ct_comp.py`](../pipeline/zebrafish/scoring/ct_comp.py)
- **Resources:** 10 CPU, 40 GB requested, 2 min

## Step 3. Write the tables of abundance, depletion and time course

The script has three parts, selected by the arguments `f`, `g` and `h`.

- `f`, cell-type abundance. Generated cells receive a cell type from the classifier of the target. Measured and control
  proportions use the labels of the atlas. The log2 fold change of each proportion against the plate-matched control uses a
  pseudocount of 0.001. A cell type is kept if its proportion exceeds 0.5% in the measured or in the control cells.
- `g`, depletion score, for the two example knockouts. For each of at most 8,000 plate-matched control cells at 36 hpf, the
  script finds the 50 nearest neighbours among control and knockout cells in the control PCA. The score is the log2 odds of
  knockout cells among the neighbours minus the log2 odds expected from the two set sizes; negative values mean depletion.
  Measured scores use at most 7,500 measured knockout cells. Predicted scores use the generated cells of three seeds. The
  control cells are embedded with t-SNE (ALLCools) for display.
- `h`, time course. Each generated cell of step 1 receives the cell type of its nearest neighbour among at most 300,000
  cells of the training conditions of H4 in the control PCA. Measured fractions use the labels of the atlas.

```bash
python pipeline/zebrafish/scoring/bio_tables.py f g h
```

- **Inputs:** `W/predictions_v3/` and the manifests, `W/predictions_tc/` (step 1), `W/embedding/{ctrl_pca.joblib, X_ctrlpca.npy, ct_lr_cache/}`, `W/splits/v3/H4.json`, `W/data/zscape_1925_lognorm.h5ad`
- **Outputs:** `W/figure_tables/`, stored under the same names in `source_data/zebrafish/`: `fig5_e_abundance.csv`, `fig5_e_abundance_r.csv` (part `f`); `fig5_f_depletion.csv`, `fig5_f_depletion_ct.csv`, `fig5_f_depletion_r.csv` (part `g`); `fig5_g_timecourse.csv` (part `h`)
- **Scripts:** [`pipeline/zebrafish/scoring/bio_tables.py`](../pipeline/zebrafish/scoring/bio_tables.py), [`pipeline/zebrafish/scoring/analyze_comprehensive_zscape.py`](../pipeline/zebrafish/scoring/analyze_comprehensive_zscape.py) (cell-type assignment of part `f`)
- **Resources:** 8 CPU, 32 GB requested, 1 to 3 min

## Step 4. Draw Figure S12A and S12F

Axes 1 and 2 are Figure S12A: for tbx16+msgn1 and cdx4+cdx1a at 36 hpf, the log2 fold change in the abundance of each cell
type relative to plate-matched control embryos, predicted by Devo against measured (48 and 49 cell types). Dots are coloured
by germ layer. The gray line of a cell type is the range over single measured embryos. The two cell types with the largest
absolute measured change are labeled. Axes 3 is Figure S12F: the Pearson r between predicted and measured log2 fold changes
for each of the 8 held-out combinations. Bars show the mean and error bars the s.e.m., and all dots are drawn. Source Ctrl is
the 18-hpf source cells unchanged, Target Ctrl is control cells of the target stage, and Single embryo is the mean correlation
between single measured embryos and all embryos.

![Figure S12A and S12F](img/FigureS12/figS12af_abundance.png)

```bash
python code/zebrafish/plot_knockout_biology.py abundance
```

- **Inputs:** `source_data/zebrafish/fig5_e_abundance.csv`, `fig5_e_abundance_r.csv` (step 3)
- **Outputs:** `panels/FigureS12/figS12af_abundance.pdf`
- **Scripts:** [`code/zebrafish/plot_knockout_biology.py`](../code/zebrafish/plot_knockout_biology.py), [`code/zebrafish/zs_common.py`](../code/zebrafish/zs_common.py)

## Step 5. Draw Figure 4G, 4H, S12B and S12C

Row 2 of the file (cdx4+cdx1a at 36 hpf) is Figure 4G and 4H. Row 1 (tbx16+msgn1 at 36 hpf) is Figure S12B and S12C. Each
row shows a t-SNE of 8,000 plate-matched control cells at 36 hpf. The left map marks the four cell types with the lowest
mean measured depletion score. The middle and right maps show the depletion score of each control cell from measured
knockout cells and from Devo-generated cells; the colour limit is the 99th percentile of the absolute measured score,
rounded up. The scatter plot shows the mean score per cell type, predicted against measured, with the Pearson r in the
title. It uses the cell types with at least 30 of the 8,000 control cells (50 for cdx4+cdx1a, 48 for tbx16+msgn1).

![Figure 4G, 4H, S12B and S12C](img/Figure4/fig4gh_figS12bc_depletion.png)

```bash
python code/zebrafish/plot_knockout_biology.py depletion
```

- **Inputs:** `source_data/zebrafish/fig5_f_depletion.csv` (one row per control cell), `fig5_f_depletion_ct.csv` (one row per cell type) (step 3)
- **Outputs:** `panels/Figure4/fig4gh_figS12bc_depletion.pdf`
- **Scripts:** [`code/zebrafish/plot_knockout_biology.py`](../code/zebrafish/plot_knockout_biology.py). The script needs the package ALLCools for `categorical_scatter`.

## Step 6. Draw Figure S12D

The panel has one heat map per knockout (tbx16+msgn1 and cdx4+cdx1a at 36 hpf). Rows are 20 genes: among the 50 genes of
the knockout-effect score, the 10 most decreased and the 10 most increased by the measured effect over all embryos. Columns
are the measured effect and the effects predicted by Devo, STATE and CellFlow (means over training seeds). The colour limit
of each heat map is its largest absolute value. Rows carry zebrafish gene symbols, which are taken from the gene map of the
atlas.

![Figure S12D](img/FigureS12/figS12d_degs.png)

```bash
python code/zebrafish/plot_figS12d_degs.py
```

- **Inputs:** `source_data/zebrafish/ct_comp_7_H4xS2_deg.csv` (step 2), `source_data/zebrafish/gene_map_1925.csv` (step 1 of [the first page](4b_01_zebrafish_atlas_and_designs.md))
- **Outputs:** `panels/FigureS12/figS12d_degs.pdf` and `.csv`
- **Scripts:** [`code/zebrafish/plot_figS12d_degs.py`](../code/zebrafish/plot_figS12d_degs.py)

## Step 7. Draw Figure 4I and S12E

Axes 3 and 4 of the file (periderm and fin fold in cdx4+cdx1a) are Figure 4I. Axes 1 and 2 (mature fast muscle and mature
slow muscle in tbx16+msgn1) are Figure S12E. Each axes shows the percentage of cells of one type from 18 to 36 hpf, with and
without the knockout. Lines show the mean of three training seeds and bands the minimum and maximum. Both lines start from
the fraction among the 18-hpf source cells. Diamonds are measured values over all embryos, and small dots are single embryos.
Shading marks the stages at which the knockout was in training.

![Figure 4I and S12E](img/Figure4/fig4i_figS12e_timecourse.png)

```bash
python code/zebrafish/plot_knockout_biology.py timecourse
```

- **Inputs:** `source_data/zebrafish/fig5_g_timecourse.csv` (step 3)
- **Outputs:** `panels/Figure4/fig4i_figS12e_timecourse.pdf`
- **Scripts:** [`code/zebrafish/plot_knockout_biology.py`](../code/zebrafish/plot_knockout_biology.py)

## Notes

- The nearest-neighbour search (pynndescent) and the t-SNE of step 3 are not bitwise repeatable. A new run gives depletion
  scores that differ for a small number of cells and a t-SNE map with slightly different coordinates.
- The tables of step 3 keep the prefix `fig5_` in their file names. They belong to Figure 4 and Figure S12.
<!-- nav -->
[Contents](README.md) | Previous: [Zebrafish knockout atlas: later stages predicted from early stages](4b_04_zebrafish_later_stages.md) | Next: [Zebrafish knockout atlas: held-out knockouts, held-out stages and the pretrained model](4b_06_zebrafish_heldout_knockouts_and_stages.md)
