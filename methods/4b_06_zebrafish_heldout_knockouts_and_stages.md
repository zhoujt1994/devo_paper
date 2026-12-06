<!-- nav -->
[Contents](README.md) | Previous: [Zebrafish knockout atlas: tissue defects of the knockouts](4b_05_zebrafish_tissue_defects.md) | Next: [Mouse brain aging: data and software](5_00_data_and_software.md)
# Zebrafish knockout atlas: held-out knockouts, held-out stages and the pretrained model

**Results section:** Devo predicts how genetic knockouts alter zebrafish development  
**Paragraph of the main text:** "Finally, we tested the generalization of the knockout condition itself and of the stage coordinate ..."  
**Figures:** S11G, S11H, S11I

The last part tests two harder forms of generalization and one training choice. In held-out set H2, five knockouts (cdx4,
egr2b, smo, tbxta, zc4h2) are absent from training at every stage, so the models know them only through their tokens (test
`3_H2xS1`). In held-out set H3, every condition at 48 hpf is absent, so the stage coordinate itself is new (test
`4_H3xS3`). The third comparison is between Devo trained from random initialization (`lat_sc`) and Devo that starts from the
embryo model and keeps embryo data in training (`lat_ft`; step 2 of
[Zebrafish knockout atlas: training and predictions of Devo, STATE and CellFlow](4b_02_zebrafish_training_and_predictions.md)).
The held-out sets are defined in step 4 of
[Zebrafish knockout atlas: atlas, embedding and held-out designs](4b_01_zebrafish_atlas_and_designs.md). No new table is
computed on this page. All three steps draw the knockout effect (column `deg50_r`), which is step 6 of
[Zebrafish knockout atlas: scores, and the held-out knockout x stage combinations](4b_03_zebrafish_heldout_combinations.md).

## Step 1. Draw Figure S11G

The left axes show the knockout effect for the 5 knockouts that are held out at every stage (test `3_H2xS1`, n = 16
combinations), predicted from control cells of the target stage. The methods are Devo, STATE, CellFlow and Perturb Mean
(control cells of the target stage plus the mean effect of the training knockouts). Bars show the mean and error bars the
s.e.m.; P values are from two-sided Wilcoxon signed-rank tests of STATE and of CellFlow against Devo, paired by combination.
The right axes of the file show the same scores with one group per knockout and one dot per stage.

![Figure S11G](img/FigureS11/figS11g_unseen_knockout.png)

```bash
python code/zebrafish/plot_figS11.py g
```

- **Inputs:** `source_data/zebrafish/ko_deg_per_target.csv`
- **Outputs:** `panels/FigureS11/figS11g_unseen_knockout.pdf` and `.csv`
- **Scripts:** [`code/zebrafish/plot_figS11.py`](../code/zebrafish/plot_figS11.py), [`code/zebrafish/zs_common.py`](../code/zebrafish/zs_common.py)

## Step 2. Draw Figure S11H

The panel shows the knockout effect for the conditions that are held out at 48 hpf and predicted from cells of the same
knockout at 36 hpf (test `4_H3xS3`). The held-out set also contains the control condition at 48 hpf. It is excluded here,
because a control has no knockout effect, so n = 14. The source cells unchanged are the Copy Stage reference of this test.

![Figure S11H](img/FigureS11/figS11h_unseen_stage.png)

```bash
python code/zebrafish/plot_figS11.py h
```

- **Inputs:** `source_data/zebrafish/ko_deg_per_target.csv`
- **Outputs:** `panels/FigureS11/figS11h_unseen_stage.pdf` and `.csv`
- **Scripts:** [`code/zebrafish/plot_figS11.py`](../code/zebrafish/plot_figS11.py)

## Step 3. Draw Figure S11I

The panel has three axes, one per design: held-out knockout x stage combinations predicted from 18-hpf control cells (test
`2_H1xS2`, n = 14), later stages (test `7_H4xS2`, n = 8) and unseen knockouts (test `3_H2xS1`, n = 16). Each dot is one
combination: the knockout effect of the pretrained arm (`lat_ft`) against the knockout effect of the arm with random
initialization (`lat_sc`). Each axes carries the P value of a two-sided Wilcoxon signed-rank test.

![Figure S11I](img/FigureS11/figS11i_pretrained.png)

```bash
python code/zebrafish/plot_figS11.py i
```

- **Inputs:** `source_data/zebrafish/ko_deg_per_target.csv`
- **Outputs:** `panels/FigureS11/figS11i_pretrained.pdf` and `.csv`
- **Scripts:** [`code/zebrafish/plot_figS11.py`](../code/zebrafish/plot_figS11.py)

## Notes

- All panels of Figure S11 except panel D can be drawn with one command, `python code/zebrafish/plot_figS11.py`. Panel D
  is drawn in step 9 of
  [Zebrafish knockout atlas: scores, and the held-out knockout x stage combinations](4b_03_zebrafish_heldout_combinations.md).
- The tests `3_H2strictxS1` and `5_H3xS2` are scored by the pipeline and are in the stored tables, but no panel shows them.
<!-- nav -->
[Contents](README.md) | Previous: [Zebrafish knockout atlas: tissue defects of the knockouts](4b_05_zebrafish_tissue_defects.md) | Next: [Mouse brain aging: data and software](5_00_data_and_software.md)
