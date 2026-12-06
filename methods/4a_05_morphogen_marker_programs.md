<!-- nav -->
[Contents](README.md) | Previous: [Morphogen screen: cross-validation over factor sets](4a_04_morphogen_cross_validation.md) | Next: [Morphogen screen: a dose level that is absent from training](4a_06_morphogen_heldout_dose.md)
# Morphogen screen: marker programs of known morphogen biology

**Results section:** Devo predicts the response to untested morphogen combinations  
**Paragraph of the main text:** "We then asked whether the predicted responses reproduce known morphogen biology ..."  
**Figures:** 4C, S10D, S10E

The response R2 is computed on the genes that change most. This page asks a more specific question: do the predictions
reproduce the known effects of the factors on small sets of marker genes? Three programs are drawn: targets of retinoic acid
(`RA_targets`: CYP26A1, CRABP1, CRABP2, RARB, HOXA1), posterior identity (`posterior`: HOXA2, HOXB2, HOXB4, HOXB5, GBX2) and
anterior identity (`anterior`: FOXG1, SIX3, OTX2, EMX2, LHX2). The inputs are the predictions of the deployed split
(steps 3 to 6 of [held-out cocktails of the deployed split](4a_02_morphogen_heldout_combinations.md)), the table
`panelB_model_arms.csv` of step 7 of that page, and the expression matrix, the gene panel and the list of the training
cocktails of [gene panels, design and deployed split](4a_01_morphogen_panels_design_and_split.md). Step 1 scores the programs
and fits their association with the factors in the measured data; step 2 draws this association (Figure S10D). Step 3
repeats the scoring with the Devo runs of the figures, and step 4 draws predicted against measured change (Figure 4C and
Figure S10E, one panel file).

## Step 1. Score the marker programs and fit their association with the factors

The program score of a cell is the mean over the program genes of the z-score of the gene; mean and standard deviation of a
gene are computed over all measured cells of the test set. The score of a well is the mean over its cells. The change of a
well is the score of the treated cells minus the score of the paired control cells, for the measured cells and for the
generated cells of each model. The script computes this for the 162 held-out wells and for the runs of the first launchers
(Devo, STATE, CellFlow), and puts `additive` and `Linear` on the same scale. It correlates predicted with measured change
over wells (Pearson and Spearman; 2,000 bootstrap samples of wells for the intervals). In the measured data of all wells of
the kept plates (282 wells) it also fits, per program, a linear model of the change on the presence of each factor with
plate fixed effects. The gene lists of six programs are in the script; the paper uses three of them.

```bash
python pipeline/morphogen/scoring/m3_marker_programs.py
```

- **Inputs:** predictions of steps 4 to 6 and `panelB_model_arms.csv` (step 7) of
  [held-out cocktails of the deployed split](4a_02_morphogen_heldout_combinations.md); `morphogen_panel1980.csv`,
  `morphogen_adata_panel1980_processed.h5ad` and `train_cocktails_from_train_zarr.txt` (steps 4 and 6 of
  [gene panels, design and deployed split](4a_01_morphogen_panels_design_and_split.md))
- **Outputs:** `$DEVO_PAPER_WORK/morphogen/morphogen/m3_*.csv`; in the repository:
  `source_data/morphogen/morphogen/m3_program_correlations.csv`, `m3_realdata_all_wells.csv`,
  `m3_realdata_factor_association.csv`
- **Scripts:** [`pipeline/morphogen/scoring/m3_marker_programs.py`](../pipeline/morphogen/scoring/m3_marker_programs.py),
  [`pipeline/morphogen/lib/score_model_arms_v3.py`](../pipeline/morphogen/lib/score_model_arms_v3.py) (imported)
- **Resources:** 8 CPUs, 48 GB; 3 min 16 s

## Step 2. Draw Figure S10D

Only measured cells enter this panel. Left: heat map of the t statistic of the presence of each factor (BMP4, CHIR, FGF8, RA,
SHH, XAV) in the linear model of step 1 for each program (282 wells). The colour limits are -16 and 16, and the number in a
matrix cell is the t statistic. Right: measured change of the program score, centred per plate, for wells without and with
RA (RA targets and posterior programs; 189 and 93 wells) and without and with XAV (anterior program; 215 and 67 wells). A box
shows the median and the interquartile range, whiskers extend to 1.5 times the interquartile range, and every well is a dot.
The script writes the plotted numbers to `stats_S10D.csv`.

![Figure S10D](img/FigureS10/figS10d_realdata_factor_programs.png)

```bash
python code/morphogen/make_fig4_morph.py S10D
```

- **Inputs:** `source_data/morphogen/morphogen/m3_realdata_factor_association.csv` (rows `background == all`; columns
  `program`, `factor`, `t`), `m3_realdata_all_wells.csv` (one row per well: plate, doses of the six factors, change of the
  program scores) (step 1)
- **Outputs:** `panels/FigureS10/figS10d_realdata_factor_programs.pdf`, `panels/FigureS10/stats_S10D.csv`
- **Scripts:** [`code/morphogen/make_fig4_morph.py`](../code/morphogen/make_fig4_morph.py)

## Step 3. Score the marker programs of the Devo runs of the figures

`m3_marker_programs_random.py` is the scoring of step 1 with three models added: the Devo runs `random_s42`, `random_s7` and
`random_s13` (label `Devo random`). The output folder is `m3_rescore`. `validate_m3.py` then asserts that the columns of the
other methods equal those of step 1 (tolerance 1e-6) and that the new columns are present.

```bash
python pipeline/morphogen/scoring/m3_marker_programs_random.py
python pipeline/morphogen/scoring/validate_m3.py
```

- **Inputs:** as step 1; predictions of step 3 of
  [held-out cocktails of the deployed split](4a_02_morphogen_heldout_combinations.md); output of step 1
- **Outputs:** `$DEVO_PAPER_WORK/morphogen/m3_rescore/m3_*.csv`; in the repository:
  `source_data/morphogen/m3_rescore/m3_per_well_scores.csv`, `m3_program_correlations.csv`
- **Scripts:** [`pipeline/morphogen/scoring/m3_marker_programs_random.py`](../pipeline/morphogen/scoring/m3_marker_programs_random.py),
  [`pipeline/morphogen/scoring/validate_m3.py`](../pipeline/morphogen/scoring/validate_m3.py)
- **Resources:** 8 CPUs, 32 GB; 4 min 9 s

## Step 4. Draw Figure 4C and Figure S10E

The panel file has three axes. The first two (RA targets, posterior) are Figure 4C. The third (anterior) is Figure S10E. One
dot is one held-out well (162 wells). The x axis is the measured change of the program score and the y axis is the change
that Devo predicts; the dots show Devo seed 42. The r values in the corner are Pearson correlations over wells: the mean of
the three seeds for Devo and for STATE, and one value for Additive (arm `additive`). The dashed line is y = x. The script
asserts that the STATE values are the same in the tables of step 1 and step 3, and writes the plotted numbers to
`stats_4C.csv`.

![Figure 4C and Figure S10E](img/Figure4/fig4c_marker_programs.png)

```bash
python code/morphogen/make_fig4_morph.py 4C
```

- **Inputs:** `source_data/morphogen/m3_rescore/m3_per_well_scores.csv` (columns `program`, `measured_delta`,
  `Devo random s{42,7,13}_delta`, `STATE s{42,7,13}_delta`, `additive_delta`), `m3_rescore/m3_program_correlations.csv`
  (rows `background == all`) (step 3); `source_data/morphogen/morphogen/m3_program_correlations.csv` (step 1)
- **Outputs:** `panels/Figure4/fig4c_marker_programs.pdf`, `panels/Figure4/stats_4C.csv`
- **Scripts:** [`code/morphogen/make_fig4_morph.py`](../code/morphogen/make_fig4_morph.py)

## Notes

- `python code/morphogen/make_fig4_morph.py` without an argument draws all panels of the script (4B, 4C, S10B, S10C, S10D,
  S10F).
- The tables of steps 1 and 3 hold rows of CellFlow and of the Devo runs of the first launcher. The panels do not draw them.
<!-- nav -->
[Contents](README.md) | Previous: [Morphogen screen: cross-validation over factor sets](4a_04_morphogen_cross_validation.md) | Next: [Morphogen screen: a dose level that is absent from training](4a_06_morphogen_heldout_dose.md)
