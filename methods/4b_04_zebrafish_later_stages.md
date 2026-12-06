<!-- nav -->
[Contents](README.md) | Previous: [Zebrafish knockout atlas: scores, and the held-out knockout x stage combinations](4b_03_zebrafish_heldout_combinations.md) | Next: [Zebrafish knockout atlas: tissue defects of the knockouts](4b_05_zebrafish_tissue_defects.md)
# Zebrafish knockout atlas: later stages predicted from early stages

**Results section:** Devo predicts how genetic knockouts alter zebrafish development  
**Paragraph of the main text:** "We next asked whether the later effects of a knockout can be predicted from its early stages ..."  
**Figures:** 4F, S11E, S11F

The second design asks whether the effect of a knockout at later stages can be predicted when the models have seen the
knockout only at early stages. Held-out set H4 holds five knockouts that were profiled at three or more stages (noto, mafba,
tbx1, cdx4+cdx1a and tbx16+msgn1). Their stages up to 24 hpf stay in training, and the 8 combinations at 36 and 48 hpf are
held out (step 4 of [Zebrafish knockout atlas: atlas, embedding and held-out designs](4b_01_zebrafish_atlas_and_designs.md)).
The models of H4 predict these combinations from control cells at 18 hpf (test `7_H4xS2`) and from cells of the same knockout
at 24 hpf (test `6_H4xS3`); the predictions come from steps 6 to 9 of
[Zebrafish knockout atlas: training and predictions of Devo, STATE and CellFlow](4b_02_zebrafish_training_and_predictions.md).
No new table is computed on this page. The three steps draw panels from the knockout effect, the energy distance to the
measured cells and the energy distance to the source cells, which are steps 5, 6 and 7 of
[Zebrafish knockout atlas: scores, and the held-out knockout x stage combinations](4b_03_zebrafish_heldout_combinations.md).

## Step 1. Draw Figure 4F

The panel shows the knockout effect (Pearson r over 50 genes, column `deg50_r`) of each of the 8 held-out combinations of
test `7_H4xS2`, one row per combination. Each row has one dot per method: Devo, STATE, CellFlow, Source Ctrl (the 18-hpf
source cells unchanged) and Copy Effect (control cells of the target stage plus the effect of the knockout at its last
training stage). A vertical mark shows the replicate embryos, that is, one half of the embryos scored against the other
half.

![Figure 4F](img/Figure4/fig4f_later_stages.png)

```bash
python code/zebrafish/plot_fig4ef_knockout_effect.py later
```

- **Inputs:** `source_data/zebrafish/ko_deg_per_target.csv`
- **Outputs:** `panels/Figure4/fig4f_later_stages.pdf` and `.csv`
- **Scripts:** [`code/zebrafish/plot_fig4ef_knockout_effect.py`](../code/zebrafish/plot_fig4ef_knockout_effect.py), [`code/zebrafish/zs_common.py`](../code/zebrafish/zs_common.py)

## Step 2. Draw Figure S11E

The left axes show the energy distance between generated and measured cells (column `edist_ctrlpca`) for the 8 combinations
of test `7_H4xS2`. Bars show the mean and error bars the s.e.m.; every combination is drawn as a dot. P values are from
two-sided Wilcoxon signed-rank tests of STATE and of CellFlow against Devo, paired by combination. The right axes of the
file show the energy distance to the 18-hpf source cells.

![Figure S11E](img/FigureS11/figS11e_edist_later.png)

```bash
python code/zebrafish/plot_figS11.py e
```

- **Inputs:** `source_data/zebrafish/seed_per_target.csv`, `source_data/zebrafish/edist_source.csv`
- **Outputs:** `panels/FigureS11/figS11e_edist_later.pdf` and `.csv`
- **Scripts:** [`code/zebrafish/plot_figS11.py`](../code/zebrafish/plot_figS11.py)

## Step 3. Draw Figure S11F

The panel compares two sources for Devo. For each of the 8 combinations, the knockout effect of the prediction from knockout
cells at 24 hpf (test `6_H4xS3`) is drawn against the knockout effect of the prediction from control cells at 18 hpf (test
`7_H4xS2`). Both predictions are made in a single step by the same models.

![Figure S11F](img/FigureS11/figS11f_source.png)

```bash
python code/zebrafish/plot_figS11.py f
```

- **Inputs:** `source_data/zebrafish/ko_deg_per_target.csv`
- **Outputs:** `panels/FigureS11/figS11f_source.pdf` and `.csv`
- **Scripts:** [`code/zebrafish/plot_figS11.py`](../code/zebrafish/plot_figS11.py)
<!-- nav -->
[Contents](README.md) | Previous: [Zebrafish knockout atlas: scores, and the held-out knockout x stage combinations](4b_03_zebrafish_heldout_combinations.md) | Next: [Zebrafish knockout atlas: tissue defects of the knockouts](4b_05_zebrafish_tissue_defects.md)
