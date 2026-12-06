<!-- nav -->
[Contents](README.md) | Previous: [Lung adenocarcinoma progression: accuracy of the predicted change, composition and cell states](6_02_lung_change_accuracy_composition_states.md)
# Lung adenocarcinoma progression: spatial maps, pairing weight and the learned representation of the microenvironment

**Results section:** Devo predicts the progression of lung precursor lesions  
**Paragraph of the main text:** "Progression also differs between parts of a lesion ..."; "Finally, we asked what Devo spatial learns from the surroundings of a spot ..."  
**Figures:** 6E, 6F, S17B, S17C, S17D, S17E

This page asks three questions. Do the predictions reproduce where in the precursor lesion each gene is high or low at the LUAD
stage (steps 1 to 3)? Does this result depend on the weight of spot position in the pairing of precursor and LUAD spots (steps
4 to 6)? What does Devo spatial learn from the surroundings of a spot (steps 7 to 10)? The inputs are the paired store, the
trained Devo spatial model and the prediction dumps of
[dataset, pairs, training and prediction](6_01_lung_dataset_pairs_training_prediction.md) (steps 3 to 6 there), and the map
tables of [accuracy of the predicted change, composition and cell states](6_02_lung_change_accuracy_composition_states.md)
(step 3 there).

## Step 1. Draw Figure 6E

Smoothed maps of HORMAD1, SMOC2 and KRT15 in the held-out AIS patient (P3): source, real LUAD, Devo spatial, Devo no spatial
and Linear sc. A value is drawn at the position of the source spot and is the mean over the 15 nearest spots. Each map has its
own colour scale from the 1st to the 99th percentile. r is the Pearson r with the real LUAD map.

![Figure 6E](img/Figure6/fig6e_maps.png)

```bash
python code/lung/draw_fig6_lung.py
```

- **Inputs:** `source_data/lung/{c_maps_P3.npz,c_gene_spatial_pcc_P3.csv}` (step 3 of [accuracy of the predicted change, composition and cell states](6_02_lung_change_accuracy_composition_states.md)); the script also reads the tables of Figures 6B to 6D and writes those panels (step 5 of that page)
- **Outputs:** `panels/Figure6/fig6e_maps.{svg,pdf,png}`
- **Scripts:** [`code/lung/draw_fig6_lung.py`](../code/lung/draw_fig6_lung.py), [`code/aging/paperstyle.py`](../code/aging/paperstyle.py), [`code/aging/page_style.py`](../code/aging/page_style.py)

## Step 2. Compute the map correlation of every differentially expressed gene

For P1 and P3 and every DEG of the transition, the script computes the Pearson r between the smoothed predicted map and the
smoothed real LUAD map (mean over the 15 nearest source spots; the test pairs of the store). Models: Devo spatial, Devo no
spatial and Linear sc (fit over all pairs).

```bash
python pipeline/lung/scoring/prep_lung_maps_transitions.py
```

- **Inputs:** `$DEVO_PAPER_WORK/lung/datasets/lung_moscot_npy/`; `$DEVO_PAPER_WORK/lung/results/lung_visium_s100_dyn10k_{nbrmean,nospat}/preds_dump.npz`
- **Outputs:** `$DEVO_PAPER_WORK/lung/tables/supp_general/lung_maps_transitions_pergene.csv` (copy in `source_data/lung/`)
- **Scripts:** [`pipeline/lung/scoring/prep_lung_maps_transitions.py`](../pipeline/lung/scoring/prep_lung_maps_transitions.py), [`pipeline/lung/scoring/linsc_lung.py`](../pipeline/lung/scoring/linsc_lung.py)

## Step 3. Draw Figures S17B and S17C

Two scatter plots per patient with one dot per DEG: x is Linear sc (left) or Devo no spatial (right), y is Devo spatial. The
value is the map r of step 2. Figure S17B: the held-out AIS patient P3 (428 DEGs).

![Figure S17B](img/FigureS17/figS17b_maps_P3_AIS.png)

Figure S17C: the held-out AAH patient P1 (352 DEGs). The insets give the number of genes above the diagonal and the P value of a
two-sided Wilcoxon signed-rank test over genes. The script computes both and writes them to a table.

![Figure S17C](img/FigureS17/figS17c_maps_P1_AAH.png)

```bash
python code/lung/draw_figS17_maps.py
```

- **Inputs:** `source_data/lung/lung_maps_transitions_pergene.csv` (step 2)
- **Outputs:** `panels/FigureS17/{figS17b_maps_P3_AIS,figS17c_maps_P1_AAH}.{svg,pdf,png}`; `panels/FigureS17/lung_maps_transitions_tests.csv` (copy in `source_data/lung/`)
- **Scripts:** [`code/lung/draw_figS17_maps.py`](../code/lung/draw_figS17_maps.py)

## Step 4. Pair the spots of P3 again with four weights of spot position

The real LUAD map of a precursor section depends on the pairing, which weighs expression against spot position (alpha). The
script pairs the held-out patient P3 again for the weights given on the command line. It reproduces the subsample of step 3 of
[dataset, pairs, training and prediction](6_01_lung_dataset_pairs_training_prediction.md) by replaying its random stream, and
asserts that the subsample covers the source spots of the stored pairs. moscot is solved with the same settings (epsilon 0.01,
same marginals): a SpatioTemporalProblem for alpha > 0 and a TemporalProblem (expression cost only) for alpha = 0. The models
are not trained again. The step needs a GPU and the moscot environment.

```bash
python pipeline/lung/data_prep/repair_p3.py 0.5 0.0 0.25 0.9
```

- **Inputs:** `$DEVO_PAPER_WORK/lung/datasets/lung_moscot/{lung_moscot_clean.h5ad,moscot_all_pairs.parquet}`
- **Outputs:** `$DEVO_PAPER_WORK/lung/tables/alpha_sweep/pairs_P3_alpha{0.5,0.0,0.25,0.9}.parquet`
- **Scripts:** [`pipeline/lung/data_prep/repair_p3.py`](../pipeline/lung/data_prep/repair_p3.py)

## Step 5. Score the maps of P3 under each pairing

The predictions depend only on the source spot, so they stay fixed; only the real map changes with the pairing. For alpha = 0.5
(the pairing of the figures), 0.25, 0.9 and 0, `score5l.py` computes the map r of every DEG of P3 for Devo spatial, Devo no
spatial, the ridge regression, Linear sc and the unchanged source. It also writes a rotation null for the pairing of the figures
(the section is rotated by a random angle about its centre, 200 draws, seed 0). `score5l_linsc.py` compares Devo spatial with both
fits of Linear sc under alpha 0.5 and alpha 0, with a two-sided Wilcoxon signed-rank test and a sign test over genes.

```bash
python pipeline/lung/scoring/score5l.py
python pipeline/lung/scoring/score5l_linsc.py
```

- **Inputs:** `$DEVO_PAPER_WORK/lung/tables/alpha_sweep/pairs_P3_alpha*.parquet` (step 4); `$DEVO_PAPER_WORK/lung/tables/lung/c_gene_spatial_pcc_P3.csv`; `$DEVO_PAPER_WORK/lung/datasets/lung_moscot_npy/`; `$DEVO_PAPER_WORK/lung/results/lung_visium_s100_dyn10k_{nbrmean,nospat}/preds_dump.npz`
- **Outputs:** `$DEVO_PAPER_WORK/lung/tables/alpha_sweep/{score5l_pairing.csv,score5l_pairing_summary.csv,score5l_linsc_pergene.csv,score5l_linsc_tests.csv}` (copies in `source_data/lung/`) and `score5l_rotation_null.csv`
- **Scripts:** [`pipeline/lung/scoring/score5l.py`](../pipeline/lung/scoring/score5l.py), [`pipeline/lung/scoring/score5l_linsc.py`](../pipeline/lung/scoring/score5l_linsc.py), [`pipeline/lung/scoring/linsc_lung.py`](../pipeline/lung/scoring/linsc_lung.py)

## Step 6. Draw Figure S17D

Left: the mean map r over the 428 DEGs of P3, per method, against the weight alpha. Right: the percentage of DEGs for which
Devo spatial is closer to the real map than Devo no spatial, and than the precursor map. `*` marks P < 0.05 (two-sided Wilcoxon
signed-rank test over genes, computed by the script). The grey band marks alpha = 0.5, the weight of the training pairs.

![Figure S17D](img/FigureS17/figS17d_pairing_weight.png)

```bash
python code/lung/draw_figS17d_pairing_weight.py
```

- **Inputs:** `source_data/lung/score5l_pairing.csv` (step 5)
- **Outputs:** `panels/FigureS17/figS17d_pairing_weight.{pdf,png}`; `panels/FigureS17/S16D_pairing_weight_tests.csv` (copy in `source_data/lung/`)
- **Scripts:** [`code/lung/draw_figS17d_pairing_weight.py`](../code/lung/draw_figS17d_pairing_weight.py)

## Step 7. Extract the representations of the microenvironment

The microenvironment input of a source spot is the mean expression of its 6 nearest spots (1,500 genes). Devo spatial maps it
through the layers `spatial_embed` (Linear, SiLU, Linear). For the 24,000 held-out source spots, the script stores four
representations: `learned` (output of `spatial_embed` of the trained model), `random init` (the same architecture with random
weights, torch seed 0), `raw` (the input itself) and `raw PCA-50` (the standardised input projected on 50 principal components
fitted on 50,000 training spots, seed 0). It also stores the real source expression, the real paired LUAD expression, the
transition and the DEG flags.

```bash
mkdir -p $DEVO_PAPER_WORK/lung/intermediate
NPROJ_DUMP=$DEVO_PAPER_WORK/lung/intermediate/lung_niche_projection_reps.npz NPROJ_DUMP_ONLY=1 DEVO_GPU=0 \
  python pipeline/lung/inference/prep_niche_projection.py
```

- **Inputs:** `$DEVO_PAPER_WORK/lung/datasets/lung_moscot_npy/`; `$DEVO_PAPER_WORK/lung/lung15_latent_dyn_nbrmean_c10k/model.pt`; `$DEVO_PAPER_WORK/lung/results/lung_visium_s100_dyn10k_nbrmean/preds_dump.npz`
- **Outputs:** `$DEVO_PAPER_WORK/lung/intermediate/lung_niche_projection_reps.npz`
- **Scripts:** [`pipeline/lung/inference/prep_niche_projection.py`](../pipeline/lung/inference/prep_niche_projection.py)
- **Resources:** 1 GPU

## Step 8. Score how well each representation groups spots by their outcome

Per patient (P1, P3, P10), representation and gene, the script computes a kNN R squared: each spot is predicted by the mean over
its 30 nearest spots in the representation (cosine distance, the spot itself excluded), and R squared = 1 - sum of squared
residuals / total sum of squares. The target is (a) the real paired LUAD expression and (b) the real change (LUAD minus source).
The summary gives, over all genes and over the DEGs, the mean R squared of each representation, the number of genes on which
`learned` is higher, and a two-sided Wilcoxon signed-rank test over genes.

```bash
python pipeline/lung/scoring/score_niche_projection.py $DEVO_PAPER_WORK/lung/intermediate/lung_niche_projection_reps.npz $DEVO_PAPER_WORK/lung/tables/lung
```

- **Inputs:** `$DEVO_PAPER_WORK/lung/intermediate/lung_niche_projection_reps.npz` (step 7)
- **Outputs:** `$DEVO_PAPER_WORK/lung/tables/lung/{n_niche_projection_pergene.csv,n_niche_projection_summary.csv}` (copies in `source_data/lung/`)
- **Scripts:** [`pipeline/lung/scoring/score_niche_projection.py`](../pipeline/lung/scoring/score_niche_projection.py)
- **Resources:** 8 CPU cores, 1 minute, peak memory 1.6 GB

## Step 9. Draw Figure 6F

Scatter of all genes: x is the kNN R squared of the real change (LUAD minus source) from the raw mean of the neighbouring spots,
y is the same score from the learned representation of Devo spatial; mean over the held-out patients P1, P3 and P10. The colour
is the difference (learned minus raw). The labelled genes and the inset (% of progression genes and of structural genes above
the diagonal) use the gene lists `PROG` and `STRUCT` that are written in the script.

![Figure 6F](img/Figure6/fig6f_niche_embedding.png)

```bash
python code/lung/draw_fig6_niche_embedding.py
```

- **Inputs:** `source_data/lung/n_niche_projection_pergene.csv` (step 8; rows with `target` = `change (LUAD - source)`)
- **Outputs:** `panels/Figure6/fig6f_niche_embedding.{svg,pdf,png}`; `panels/Figure6/q_niche_proj_scatter.csv` (copy in `source_data/lung/`)
- **Scripts:** [`code/lung/draw_fig6_niche_embedding.py`](../code/lung/draw_fig6_niche_embedding.py)

## Step 10. Draw Figure S17E

Per gene and held-out patient (P1, P3), the panel shows the difference between the kNN R squared of the real paired LUAD
expression from the learned representation and that from the raw mean of the neighbouring spots, for 23 progression genes and
15 structural genes. Left: the trained network. Right: the same network with random weights. Lines show the median. Fractions
give the genes with a difference above 0. P is a two-sided Fisher's exact test between the two gene sets, which the script
computes.

![Figure S17E](img/FigureS17/figS17e_programmes.png)

```bash
python code/lung/draw_figS17_programmes.py
```

- **Inputs:** `source_data/lung/n_niche_projection_pergene.csv` (step 8)
- **Outputs:** `panels/FigureS17/figS17e_programmes.{svg,pdf,png}`; `panels/FigureS17/{q_niche_programmes_panel.csv,q_niche_programmes_tests.csv}` (copies in `source_data/lung/`)
- **Scripts:** [`code/lung/draw_figS17_programmes.py`](../code/lung/draw_figS17_programmes.py)

## Notes

- Steps 4 and 5 solve optimal transport on a GPU. The pairs of a new run can differ slightly from the stored pairs, so the
  scores of steps 5 and 6 can differ in the last digits.
- The file name `S16D_pairing_weight_tests.csv` of step 6 does not follow the figure number; it belongs to Figure S17D.
<!-- nav -->
[Contents](README.md) | Previous: [Lung adenocarcinoma progression: accuracy of the predicted change, composition and cell states](6_02_lung_change_accuracy_composition_states.md)
