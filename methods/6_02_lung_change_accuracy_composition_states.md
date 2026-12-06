<!-- nav -->
[Contents](README.md) | Previous: [Lung adenocarcinoma progression: dataset, pairs, training and prediction](6_01_lung_dataset_pairs_training_prediction.md) | Next: [Lung adenocarcinoma progression: spatial maps, pairing weight and the learned representation of the microenvironment](6_03_lung_maps_pairing_weight_niche_embedding.md)
# Lung adenocarcinoma progression: accuracy of the predicted change, composition and cell states

**Results section:** Devo predicts the progression of lung precursor lesions  
**Paragraph of the main text:** "Devo spatial predicted the change in expression from precursor to LUAD most accurately in both patients ..."  
**Figures:** 6B, 6C, 6D, S17A

This page scores the predictions of the held-out patients P1 (AAH to LUAD) and P3 (AIS to LUAD) against the real paired LUAD
spots. The inputs are the paired store and the prediction dumps of
[dataset, pairs, training and prediction](6_01_lung_dataset_pairs_training_prediction.md) (steps 4 and 6 there). The change from
precursor to LUAD mixes two processes: spots of each cell type change state, and the proportions of cell types shift. Steps 1 to
3 score the change over all spots and within each source cell type, and add the comparison method Linear sc. Step 4 scores the
predicted composition. Step 5 draws Figures 6B to 6D. Steps 6 and 7 follow the states of AT2 spots (Figure S17A). Step 8 scores
the change along a progression axis; no panel shows these tables. The wrapper `bash pipeline/lung/scoring/lung_4_tables.sh` runs
all table steps of this section.

## Step 1. Score the predicted change over all spots and per source cell type

For each transition, the differentially expressed genes are the genes with an absolute standardised mean difference of at least
0.25 between the two stages on spots of the training patients (per cell type for the score per cell type). The population score
(`pop_dpcc`) is the Pearson r over these genes between the real and the predicted mean change of all spots. The score per cell
type (`ct_dpcc`) is the same within each source cell type with at least 200 spots and at least 5 genes. The script also fits a
ridge regression (alpha 10, on source, mean of the 6 neighbours and one-hot stages) and scores it. `DEVO_PROT_MODELS` names the
prediction dumps and `DEVO_PROT_OUT` the output folder.

```bash
export DEVO_PROT_OUT=results/lung_protocol_benchmark/dyn10k
export DEVO_PROT_MODELS="Dyn 10k spatial=dyn10k_nbrmean:DEVO_lung15_latent_dyn_nbrmean_c10k,Dyn 10k no-spatial=dyn10k_nospat:DEVO_lung15_latent_dyn_nosp_c10k"
python pipeline/lung/scoring/130_protocol_benchmark.py
```

- **Inputs:** `$DEVO_PAPER_WORK/lung/datasets/lung_moscot_npy/`; `$DEVO_PAPER_WORK/lung/results/lung_visium_s100_dyn10k_{nbrmean,nospat}/preds_dump.npz`
- **Outputs:** `$DEVO_PAPER_WORK/lung/results/lung_protocol_benchmark/dyn10k/{pop_dpcc.csv,ct_dpcc.csv,composition.csv,offdiag.csv}`
- **Scripts:** [`pipeline/lung/scoring/130_protocol_benchmark.py`](../pipeline/lung/scoring/130_protocol_benchmark.py), [`pipeline/lung/scoring/lung_4_tables.sh`](../pipeline/lung/scoring/lung_4_tables.sh)

## Step 2. Assign a cell type to every predicted spot

A k-nearest-neighbour classifier (k = 15) is fitted on at most 60,000 LUAD spots of the training patients (seed 0) with their
TACCO labels. Every predicted spot receives a label, and the labels are compared with the labels of the paired real target
spots (macro, micro and weighted F1 over cell types with at least 200 real target spots). The script uses the same
`DEVO_PROT_MODELS` and `DEVO_PROT_OUT` as step 1. Step 3 reads its table.

```bash
python pipeline/lung/scoring/131_celltype_f1_and_comp.py
```

- **Inputs:** `$DEVO_PAPER_WORK/lung/datasets/lung_moscot_npy/`; `$DEVO_PAPER_WORK/lung/results/lung_visium_s100_dyn10k_{nbrmean,nospat}/preds_dump.npz`
- **Outputs:** `$DEVO_PAPER_WORK/lung/results/lung_protocol_benchmark/dyn10k/{celltype_knn_f1.csv,composition_detail_<patient>.csv}`
- **Scripts:** [`pipeline/lung/scoring/131_celltype_f1_and_comp.py`](../pipeline/lung/scoring/131_celltype_f1_and_comp.py)

## Step 3. Add Linear sc and write the tables of Figures 6B, 6C and 6E

Linear sc (module `linsc_lung.py`) is linear extrapolation. Per gene, one least-squares slope of expression against the stage
coordinate is fitted along the training pairs; each source spot keeps its own intercept. It has no neighbour input and no target
label. A fit over all pairs serves the population score and the maps. A fit per source cell type (at least 50 pairs) serves the
scores per cell type. The script scores Linear sc with the code of step 1 and writes the tables: `a_population_dpcc.csv`,
`b_celltype_dpcc.csv`, `b_celltype_tests.csv` (two-sided Wilcoxon signed-rank tests over the groups), `c_gene_spatial_pcc_P3.csv`
(map r of every DEG of P3) and `c_maps_P3.npz` (smoothed maps of HORMAD1, SMOC2 and KRT15). The three genes are fixed in the
script, which asserts that each passes its selection rule (see Notes).

```bash
python pipeline/lung/scoring/prep_lung_figure.py
```

- **Inputs:** `$DEVO_PAPER_WORK/lung/datasets/lung_moscot_npy/`; `$DEVO_PAPER_WORK/lung/results/lung_visium_s100_dyn10k_{nbrmean,nospat}/preds_dump.npz`; `$DEVO_PAPER_WORK/lung/results/lung_protocol_benchmark/dyn10k/{pop_dpcc.csv,ct_dpcc.csv,celltype_knn_f1.csv}` (steps 1 and 2)
- **Outputs:** `$DEVO_PAPER_WORK/lung/tables/lung/{a_population_dpcc.csv,b_celltype_dpcc.csv,b_celltype_tests.csv,c_gene_spatial_pcc_P3.csv,c_maps_P3.npz}` (copies in `source_data/lung/`), `linsc_test_preds.npz` (cache of Linear sc), and `e_celltype_f1.csv`, `d_umap_generated_P1.csv`, `f_confusion.csv`
- **Scripts:** [`pipeline/lung/scoring/prep_lung_figure.py`](../pipeline/lung/scoring/prep_lung_figure.py), [`pipeline/lung/scoring/linsc_lung.py`](../pipeline/lung/scoring/linsc_lung.py)

## Step 4. Compute the predicted cell-type composition of LUAD

Every predicted spot of P1 and P3 is labelled by the classifier of step 2. The real composition is the composition of the labels
of the paired LUAD spots. Categories are the real labels with at least 200 spots in the patient; the rest is pooled as Other.
The distance is the Jensen-Shannon divergence (base 2) between predicted and real composition, with a 95% interval from 1,000
bootstrap resamples of spots (seeds 0 to 999, the same resample for every model). Linear sc uses the fit per cell type. The
composition of the source spots is also written.

```bash
python pipeline/lung/scoring/prep_patient_composition.py
```

- **Inputs:** `$DEVO_PAPER_WORK/lung/datasets/lung_moscot_npy/`; `$DEVO_PAPER_WORK/lung/results/lung_visium_s100_dyn10k_{nbrmean,nospat}/preds_dump.npz`
- **Outputs:** `$DEVO_PAPER_WORK/lung/tables/lung/{k_patient_composition.csv,k_patient_composition_jsd.csv}` (copies in `source_data/lung/`)
- **Scripts:** [`pipeline/lung/scoring/prep_patient_composition.py`](../pipeline/lung/scoring/prep_patient_composition.py)

## Step 5. Draw Figures 6B to 6D

Figure 6B: bars of the population DEG delta-PCC (mean of P1 and P3) with one symbol per patient.

![Figure 6B](img/Figure6/fig6b_population_dpcc.png)

Figure 6C: violins of the DEG delta-PCC per cell type over 12 groups (patient x source cell type). The brackets show stars from
the P values in `b_celltype_tests.csv` (* P < 0.05, ** P < 0.01, *** P < 0.001).

![Figure 6C](img/Figure6/fig6c_celltype_dpcc.png)

Figure 6D: stacked bars of the LUAD cell-type composition of the real paired LUAD spots and of each prediction, per held-out
patient, with the Jensen-Shannon divergence to the real composition above each bar.

![Figure 6D](img/Figure6/fig6d_composition.png)

The same run of the script also writes Figure 6E, which is shown in step 1 of
[spatial maps, pairing weight and the learned representation of the microenvironment](6_03_lung_maps_pairing_weight_niche_embedding.md).

```bash
python code/lung/draw_fig6_lung.py
```

- **Inputs:** `source_data/lung/{a_population_dpcc.csv,b_celltype_dpcc.csv,b_celltype_tests.csv,c_maps_P3.npz,c_gene_spatial_pcc_P3.csv}` (step 3); `source_data/lung/{k_patient_composition.csv,k_patient_composition_jsd.csv}` (step 4)
- **Outputs:** `panels/Figure6/{fig6b_population_dpcc,fig6c_celltype_dpcc,fig6d_composition,fig6e_maps}.{svg,pdf,png}`
- **Scripts:** [`code/lung/draw_fig6_lung.py`](../code/lung/draw_fig6_lung.py), [`code/aging/paperstyle.py`](../code/aging/paperstyle.py), [`code/aging/page_style.py`](../code/aging/page_style.py)

## Step 6. Project the AT2 spots on the LUAD state space

The state space is 30 principal components of at most 60,000 LUAD spots of the training patients (seed 0; genes standardised
with their mean and SD). For P1 and P3, five sets of the AT2 source spots are projected: the source, the real paired LUAD target,
and the predictions of Devo spatial, Devo no spatial and Linear sc (fit per cell type). The distance of each set to the real
target states is the energy distance in the 30 components (subsamples of 2,000 spots, mean and SD over seeds 0 to 4). A joint
UMAP of 2,500 AT2 source spots per patient (seed 0) is stored for the drawing.

```bash
python pipeline/lung/scoring/prep_state_transition.py
```

- **Inputs:** `$DEVO_PAPER_WORK/lung/datasets/lung_moscot_npy/`; `$DEVO_PAPER_WORK/lung/results/lung_visium_s100_dyn10k_{nbrmean,nospat}/preds_dump.npz`
- **Outputs:** `$DEVO_PAPER_WORK/lung/tables/lung/{m_state_energy.csv,m_state_umap.npz}` (copies in `source_data/lung/`)
- **Scripts:** [`pipeline/lung/scoring/prep_state_transition.py`](../pipeline/lung/scoring/prep_state_transition.py)

## Step 7. Draw Figure S17A

For each of the two held-out patients, the panel shows the AT2 spots of the precursor, of the real paired LUAD and of the
prediction of each method on the joint UMAP. E is the energy distance to the real LUAD states.

![Figure S17A](img/FigureS17/figS17a_state_transition.png)

```bash
python code/lung/draw_figS17_states.py
```

- **Inputs:** `source_data/lung/{m_state_umap.npz,m_state_energy.csv}` (step 6)
- **Outputs:** `panels/FigureS17/figS17a_state_transition.{svg,pdf,png}`
- **Scripts:** [`code/lung/draw_figS17_states.py`](../code/lung/draw_figS17_states.py)

## Step 8. Score the change along a progression axis

The first script builds programs from the training patients only. The progression axis is the unit vector from the mean
epithelial AAH spot to the mean epithelial LUAD spot; three marker scores (malignancy, proliferation, stromal) are means of
z-scored genes. Per held-out patient and model, it compares the predicted with the real change of each score, over all spots and
per source cell type (at least 200 spots). The second script collects the change along the progression axis per patient and
source cell type for P1 and P3, adds Linear sc, and tests the difference in Pearson r between Devo spatial and each other model
by a paired bootstrap over the groups (10,000 resamples, seed 0).

```bash
python pipeline/lung/scoring/149_lung_progression_programmes.py
python pipeline/lung/scoring/prep_progression.py
```

- **Inputs:** `$DEVO_PAPER_WORK/lung/datasets/lung_moscot_npy/`; `$DEVO_PAPER_WORK/lung/results/lung_visium_s100_dyn10k_{nbrmean,nospat}/preds_dump.npz` (with the key `Mean_per-transition_x_ct0`)
- **Outputs:** `$DEVO_PAPER_WORK/lung/results/lung_progression/{advance.csv,group_advance.csv,spatial_change.csv,progression_axis.npy}`; `$DEVO_PAPER_WORK/lung/tables/lung/{i_progression_groups.csv,i_progression_tests.csv}` (copies in `source_data/lung/`)
- **Scripts:** [`pipeline/lung/scoring/149_lung_progression_programmes.py`](../pipeline/lung/scoring/149_lung_progression_programmes.py), [`pipeline/lung/scoring/prep_progression.py`](../pipeline/lung/scoring/prep_progression.py)

## Notes

- **Selection rule of the three genes of Figure 6E.** In `prep_lung_figure.py`, a gene passes when the smoothed map r of Devo
  spatial is at least 0.55 and exceeds that of Linear sc, of the unchanged source and of Devo no spatial by at least 0.02. The
  script prints the three genes that the rule alone selects.
- No drawing script reads the tables of step 8 (`i_progression_groups.csv`, `i_progression_tests.csv`).
<!-- nav -->
[Contents](README.md) | Previous: [Lung adenocarcinoma progression: dataset, pairs, training and prediction](6_01_lung_dataset_pairs_training_prediction.md) | Next: [Lung adenocarcinoma progression: spatial maps, pairing weight and the learned representation of the microenvironment](6_03_lung_maps_pairing_weight_niche_embedding.md)
