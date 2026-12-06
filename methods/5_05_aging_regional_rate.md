<!-- nav -->
[Contents](README.md) | Previous: [Mouse brain aging: effect of the microenvironment and its attribution](5_04_aging_microenvironment_attribution.md) | Next: [Lung adenocarcinoma progression: data and software](6_00_data_and_software.md)
# Mouse brain aging: regional rate of aging

**Results section:** Devo predicts region-dependent aging of the mouse brain  
**Paragraph of the main text:** "Brain regions differ in how fast their cells age ..."  
**Figures:** 5K, S15F

This page asks two questions. Do the cells of one type age at different rates in different brain regions in the real atlas?
Does Devo spatial reproduce these differences along a long rollout? The first question needs only the atlas and the age genes
(step 2 of [training, rollout and choice of the pairing rule](5_02_aging_training_rollout_pairing_rule.md)): steps 1 and 2
compute an age score per mouse and region and its models, and step 3 draws Figure S15F. The second question needs the rollout
dumps of the two `ot50` models (step 3 of the same page): step 4 computes predicted and real rates of aging, and step 5 draws
Figure 5K.

## Step 1. Compute the real age score per cell type, region and mouse

The age score of a cell is the mean over the 50 age genes of sign x expression / SD. The sign is the direction of the age
correlation of the section mean over the training mice; the SD is taken over 50,000 training cells (seed 0). This is the score
that the attribution of [effect of the microenvironment and its attribution](5_04_aging_microenvironment_attribution.md)
uses. Every cell of all 20 mice is scored. The script averages the score per cell type, region and mouse (groups with at least
20 cells) for four cell types. Per cell type it fits a linear mixed model on these means, score ~ age x region + batch with a
random intercept per mouse (maximum likelihood), and writes likelihood-ratio tests of the age x region terms and of all region
terms.

```bash
python pipeline/aging/scoring/prep_region_aging.py
```

- **Inputs:** `$DEVO_PAPER_WORK/aging/datasets/aging_h5ct_fwd/{X.npy,meta.json,meta.parquet}`; `$DEVO_PAPER_WORK/aging/results/aging_rollout_h5ct/age_gene_ranking.csv`
- **Outputs:** `$DEVO_PAPER_WORK/aging/tables/supp_niche/{l_region_age_score.csv,l_region_age_tests.csv}` (copies in `source_data/aging/`) and `l_region_age_slopes.csv`
- **Scripts:** [`pipeline/aging/scoring/prep_region_aging.py`](../pipeline/aging/scoring/prep_region_aging.py)

## Step 2. Fit nested models and LOESS curves of the age score

Per cell type, the script fits three nested least-squares models of the means of step 1: score ~ mouse; plus region; plus an age
slope per region. F-tests compare each model with the previous one. The test of the third model against the second model is the
test of the age x region interaction; its P value is printed in Figure S15F. The script also fits one LOESS curve per cell type
and region (statsmodels `lowess`, fraction 0.8, no robustness iterations), evaluated at 50 ages over the age range of the region.
The 95% band is the 2.5th to 97.5th percentile over 1,000 bootstrap resamples of the mice (seed 0).

```bash
python pipeline/aging/scoring/prep_region_models.py
```

- **Inputs:** `$DEVO_PAPER_WORK/aging/tables/supp_niche/l_region_age_score.csv` (step 1)
- **Outputs:** `$DEVO_PAPER_WORK/aging/tables/supp_niche/{m_region_model_fit.csv,l_region_age_tests_fixedeffects.csv,l_region_age_fit_lines.csv}` (copies in `source_data/aging/`)
- **Scripts:** [`pipeline/aging/scoring/prep_region_models.py`](../pipeline/aging/scoring/prep_region_models.py)

## Step 3. Draw Figure S15F

The panel has four axes in one row with a shared y axis: astrocytes, inhibitory neurons, microglia and oligodendrocytes. Each
axes shows the age score of real cells against age, with one LOESS curve per region and its 95% bootstrap band. A region with
fewer than 10 mice is drawn as dots (one dot per mouse) in place of a curve. The title of each axes gives the P value of the
F-test of the age x region interaction. The legend lists the regions.

![Figure S15F](img/FigureS15/figS15f_region_age_fit.png)

```bash
python code/aging/draw_figS15.py
```

- **Inputs:** `source_data/aging/l_region_age_score.csv` (step 1); `source_data/aging/{l_region_age_fit_lines.csv,l_region_age_tests_fixedeffects.csv}` (step 2). The script also reads the tables of Figures S15A to S15D and writes those panels (step 8 of [effect of the microenvironment and its attribution](5_04_aging_microenvironment_attribution.md)).
- **Outputs:** `panels/FigureS15/figS15f_region_age_fit.{svg,pdf,png}`
- **Scripts:** [`code/aging/draw_figS15.py`](../code/aging/draw_figS15.py), [`code/aging/paperstyle.py`](../code/aging/paperstyle.py), [`code/aging/page_style.py`](../code/aging/page_style.py)

## Step 4. Compute the predicted and the real rate of aging per region

For the two long rollouts and every group with at least 20 cells in the real section, the script computes the age score of the
real group mean and of the predicted group mean of each Devo model at every age of the rollout. The trajectories of the models
start at the real start section. The rate of aging is the least-squares slope of the score against age, per 10 months, for the
groups that are present at all ages in the real data and in both models. Within each cell type with at least 4 regions, the
script computes the Pearson r across regions between predicted and real slopes, and the ratio of their SD. Linear sc is not
scored: its slope is one value per cell type and gene, so its rate is the same in every region.

```bash
python pipeline/aging/scoring/regional_aging_speed.py
```

- **Inputs:** `$DEVO_PAPER_WORK/aging/datasets/aging_h5ct_fwd/{X.npy,meta.json,meta.parquet}`; `$DEVO_PAPER_WORK/aging/results/aging_rollout_h5ct/aging_h5ct_latent_{sp,nosp}_ot50/rollout_dump.pkl`; `$DEVO_PAPER_WORK/aging/tables/aging/d_trajectories.csv` (step 3 of [accuracy of the predicted change and single genes](5_03_aging_change_accuracy_single_genes.md); only the list of the 50 age genes is read)
- **Outputs:** `$DEVO_PAPER_WORK/aging/tables/regional/{regional_aging_slopes.csv,regional_aging_slope_agreement.csv}` (copies in `source_data/aging/`) and `regional_aging_scores.csv`
- **Scripts:** [`pipeline/aging/scoring/regional_aging_speed.py`](../pipeline/aging/scoring/regional_aging_speed.py)

## Step 5. Draw Figure 5K

Two scatter plots side by side (Devo spatial, Devo no spatial) show the predicted against the real rate of aging. One dot is one
cell type in one region in one long rollout, for astrocytes, microglia, oligodendrocytes and inhibitory neurons, coloured by
region. The title of each plot gives the median over cell types of the Pearson r across regions, for each batch.

![Figure 5K](img/Figure5/fig5k_regional_aging_rate.png)

```bash
python code/aging/draw_fig5k_regional_rate.py
```

- **Inputs:** `source_data/aging/{regional_aging_slopes.csv,regional_aging_slope_agreement.csv}` (step 4)
- **Outputs:** `panels/Figure5/fig5k_regional_aging_rate.{pdf,png}`
- **Scripts:** [`code/aging/draw_fig5k_regional_rate.py`](../code/aging/draw_fig5k_regional_rate.py)

## Notes

- The age score of step 4 uses the SD over 200,000 cells of the training mice (seed 0), and the sign of the sum over the two
  batches of the Spearman correlation between age and the section mean. The score of step 1 uses 50,000 cells.
<!-- nav -->
[Contents](README.md) | Previous: [Mouse brain aging: effect of the microenvironment and its attribution](5_04_aging_microenvironment_attribution.md) | Next: [Lung adenocarcinoma progression: data and software](6_00_data_and_software.md)
