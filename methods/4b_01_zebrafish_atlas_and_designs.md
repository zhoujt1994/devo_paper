<!-- nav -->
[Contents](README.md) | Previous: [Zebrafish knockout atlas: data and software](4b_00_data_and_software.md) | Next: [Zebrafish knockout atlas: training and predictions of Devo, STATE and CellFlow](4b_02_zebrafish_training_and_predictions.md)
# Zebrafish knockout atlas: atlas, embedding and held-out designs

**Results section:** Devo predicts how genetic knockouts alter zebrafish development  
**Paragraph of the main text:** "We used the zebrafish perturbation atlas ZSCAPE ..."  
**Figures:** 4D, S11A

This page prepares the zebrafish perturbation atlas and decides which knockout x stage combinations are held out. The inputs
are the downloaded atlas files and the gene panel of the embryo part, which are listed in
[Zebrafish knockout atlas: data and software](4b_00_data_and_software.md). Steps 1 and 2 build the expression matrix in the
1,925-gene panel and a principal component space that is fitted on control cells; all later distances and cell-type
assignments use this space. Step 3 ranks the knockouts by effect size, and step 4 uses the ranks to draw the held-out sets
before any model is trained. Step 5 writes the stage coordinate and the knockout tokens that condition the models. Steps 6
to 8 draw the design panels. The outputs that later pages need are the atlas file, the control PCA, the held-out sets
(`W/splits/v3/<H>.json`), the test table (`tests.csv`) and the condition tables in `W/data/tables/`.

## Step 1. Build the atlas in the gene panel

The script reads the raw count matrix of the atlas and keeps the 2,686,684 cells of `zesta.h5ad`, in the order of that
file. It copies the condition columns of `zesta.h5ad` (target genes, control flag, embryo hash). Genes are mapped from
Ensembl id to zebrafish symbol and then to human symbol, through the shared ortholog class of `HOM_AllOrganism.rpt`. Columns
that map to the same human symbol are merged by the mean of the raw counts. The matrix is restricted to the 1,925-gene
panel, scaled to 10,000 counts per cell and log1p-transformed.

```bash
python pipeline/zebrafish/data_prep/build_zscape.py
```

- **Inputs:** the three atlas files in `$DEVO_PAPER_DATA/zscape/trapnell_s3/`; `$DEVO_PAPER_DATA/zscape/zesta.h5ad`; `filtered_genes.npy`, `HOM_AllOrganism.rpt` and `zebrafish_genes.csv` in `$DEVO_PAPER_WORK/embryo/datasets/`; [`configs/ensembl_to_symbol_zebrafish.json`](../pipeline/zebrafish/configs/ensembl_to_symbol_zebrafish.json)
- **Outputs:** `W/data/zscape_raw_full.h5ad` (32,031 genes, raw counts), `W/data/zscape_1925_lognorm.h5ad`, `W/data/gene_map_1925.csv` (stored as `source_data/zebrafish/gene_map_1925.csv`, read by Figure S12D)
- **Scripts:** [`pipeline/zebrafish/data_prep/build_zscape.py`](../pipeline/zebrafish/data_prep/build_zscape.py), [`pipeline/zebrafish/data_prep/zf_gene_map.py`](../pipeline/zebrafish/data_prep/zf_gene_map.py), [`pipeline/zebrafish/zscape_common.py`](../pipeline/zebrafish/zscape_common.py)
- **Resources:** 16 CPU, 34 GB, 4 min

## Step 2. Fit the control PCA and project all cells

The script first replaces the cell-type labels of the atlas file by those of `zesta.h5ad` and adds the columns `ko` and
`hpf`; every later step needs these columns. Then it drops the genes without variance in the control cells, z-scores the data
with the mean and the standard deviation of the control cells, and fits a PCA with 100 components on the control cells
(randomized solver, seed 0). The number of significant components is chosen with the ALLCools test `significant_pc_test`
(p cutoff 0.1, 50,000 cells); the result is 56. All cells are projected. Every energy distance and every nearest-neighbour
assignment of the later pages uses these 56 components. The randomized solver does not give bitwise equal components in
two runs.

The second script writes the scaler and the PCA as plain numpy arrays, because the CellFlow environment cannot read the
pickled scikit-learn objects. CellFlow uses the arrays only for a convergence probe that is logged during training.

```bash
python pipeline/zebrafish/data_prep/embed_ctrl_pca.py
python pipeline/zebrafish/data_prep/export_ctrl_pca_portable.py
```

- **Inputs:** `W/data/zscape_1925_lognorm.h5ad` (step 1), `$DEVO_PAPER_DATA/zscape/zesta.h5ad`
- **Outputs:** `W/data/zscape_1925_lognorm.h5ad` (labels added), `W/embedding/ctrl_pca.joblib`, `W/embedding/X_ctrlpca.npy` (all cells x 100 components), `W/embedding/ctrl_pca_portable.npz`
- **Scripts:** [`pipeline/zebrafish/data_prep/embed_ctrl_pca.py`](../pipeline/zebrafish/data_prep/embed_ctrl_pca.py), [`pipeline/zebrafish/data_prep/export_ctrl_pca_portable.py`](../pipeline/zebrafish/data_prep/export_ctrl_pca_portable.py)
- **Resources:** 16 CPU, 64 GB requested, 3 min

## Step 3. Measure the effect size of every knockout

The effect size is used only to choose held-out knockouts that cover weak and strong effects. No model result enters this
choice. The first script removes sequencing depth from the 56 components: each component is regressed on log10 of the UMI
count, the slope is fitted on control cells, and the fitted term is subtracted from all cells. The second script computes,
for each of the 71 knockout x stage combinations, the energy distance between 2,000 knockout cells and 2,000 control cells of
the same stage. It divides this distance by the mean of 5 distances between two halves of the control embryos. The ratio is
written for three spaces; step 4 uses the depth-regressed space (`pca_umi`).

```bash
python pipeline/zebrafish/data_prep/integrate_umi.py
for h in 18 24 36 48 72; do python pipeline/zebrafish/data_prep/ko_effect_edist.py edist $h; done
python pipeline/zebrafish/data_prep/ko_effect_edist.py edist_agg
```

- **Inputs:** `W/data/zscape_1925_lognorm.h5ad`, `W/embedding/ctrl_pca.joblib`, `W/embedding/X_ctrlpca.npy` (step 2)
- **Outputs:** `W/embedding/X_pca_umi.npy`, `W/embedding/qc/edist_<hpf>_umi.csv`, `W/embedding/qc_ko_vs_ctrl_edist_umi.csv`
- **Scripts:** [`pipeline/zebrafish/data_prep/integrate_umi.py`](../pipeline/zebrafish/data_prep/integrate_umi.py), [`pipeline/zebrafish/data_prep/ko_effect_edist.py`](../pipeline/zebrafish/data_prep/ko_effect_edist.py)
- **Resources:** depth regression 8 CPU, 48 GB requested, 31 s; effect size 8 CPU, 16 GB, 11 to 32 s per stage

## Step 4. Define the held-out sets and the tests

Four scripts run in order, because the final design takes its choices from two earlier designs. A held-out unit is a whole
condition, so no embryo is split between training and test.

| Script | Seed | What the final design takes from it |
|---|---|---|
| `make_splits.py` | 20261119 | the table of conditions; 5 folds of knockout x stage combinations in which every knockout keeps at least one stage in training. Fold 3 becomes **H1** (15 combinations). |
| `make_splits_v2.py` | 20261120 | the knockouts are ranked by the mean effect ratio of step 3 and cut into 5 strata; one knockout is drawn per stratum (cdx4, egr2b, smo, tbxta, zc4h2). These are **H2**. **H2strict** adds every knockout that shares a target gene (cdx4+cdx1a). |
| `make_splits_v3.py` | 20261120 | writes H1, H2, H2strict and **H3** (every condition at 48 hpf, the control included), and the tests `1_H1xS1` to `5_H3xS2`. |
| `make_splits_h4.py` | 20261120 | **H4**: in each stratum, the knockouts with at least 3 measured stages and the most measured stages are kept and one is drawn. The result (noto, mafba, tbx1, cdx4+cdx1a, tbx16+msgn1) is asserted in the code. Their stages after 24 hpf are held out (8 combinations). The tests `6_H4xS3` and `7_H4xS2` are appended. |

A source of control cells is restricted to the hash plates of the target when these plates hold at least 300 control cells
of the source stage. Otherwise all control cells of the stage are used and the row has `plate_matched` = False. The test
table has one row per test, target and source (127 rows), with the source kind, the source stage and the rollout path. The
tests are listed in [Zebrafish knockout atlas: data and software](4b_00_data_and_software.md).

```bash
python pipeline/zebrafish/data_prep/make_splits.py
python pipeline/zebrafish/data_prep/make_splits_v2.py
python pipeline/zebrafish/data_prep/make_splits_v3.py
python pipeline/zebrafish/data_prep/make_splits_h4.py
```

- **Inputs:** `W/data/zscape_1925_lognorm.h5ad` (step 2), `W/embedding/qc_ko_vs_ctrl_edist_umi.csv` (step 3)
- **Outputs:** `W/splits/` (condition table, folds), `W/splits/v2/` (strata), `W/splits/v3/{H1,H2,H2strict,H3,H4}.json` (held-out and training conditions), `W/splits/v3/tests.csv` (stored as `source_data/zebrafish/tests.csv`)
- **Scripts:** [`pipeline/zebrafish/data_prep/make_splits.py`](../pipeline/zebrafish/data_prep/make_splits.py), [`pipeline/zebrafish/data_prep/make_splits_v2.py`](../pipeline/zebrafish/data_prep/make_splits_v2.py), [`pipeline/zebrafish/data_prep/make_splits_v3.py`](../pipeline/zebrafish/data_prep/make_splits_v3.py), [`pipeline/zebrafish/data_prep/make_splits_h4.py`](../pipeline/zebrafish/data_prep/make_splits_h4.py)
- **Resources:** less than 1 min each

## Step 5. Write the stage tables and the knockout tokens

The models are conditioned on a scalar developmental time u and on a token of the knockout. The first script appends the
stages 36, 48 and 72 hpf to the two stage tables of the embryo model, with u = 0.53, 0.58 and 0.64 (18 and 24 hpf are 0.44
and 0.50 in the embryo table). The three values are fixed numbers in the script. The new rows of the text-embedding table
are empty, which is valid because every zebrafish run conditions on u only (`DEVO_NO_TEXT_EMBED=1`).

The second script takes the gene vectors of `zesta.h5ad` (protein language model ESM-2, 2,560 values), centers them on the
mean of the 23 target genes and scales them to unit norm. The token of a double knockout is the mean of its two gene vectors,
scaled to unit norm. The tokens are appended to the drug table of Devo (padded with zeros to 3,072 columns) and saved for
STATE. Control cells keep the row `zebrafish_drug_none`.

```bash
python pipeline/zebrafish/data_prep/make_stage_tables.py
python pipeline/zebrafish/data_prep/make_tokens.py
```

- **Inputs:** `stage_U_label_v2_alltime.tsv`, `GPT_embeddings_stage_alltime.tsv` and `GPT_embeddings_drug.tsv` in `$DEVO_PAPER_WORK/embryo/datasets/`; `$DEVO_PAPER_DATA/zscape/zesta.h5ad`
- **Outputs:** `W/data/tables/stage_U_label_v2_alltime_zscape.tsv` (a copy is in [`configs/`](../pipeline/zebrafish/configs/stage_U_label_v2_alltime_zscape.tsv)), `W/data/tables/GPT_embeddings_stage_alltime_zscape_UONLY.tsv`, `W/data/tables/GPT_embeddings_drug_zscape.tsv`, `W/data/tables/ko_tokens_2560.npz`
- **Scripts:** [`pipeline/zebrafish/data_prep/make_stage_tables.py`](../pipeline/zebrafish/data_prep/make_stage_tables.py), [`pipeline/zebrafish/data_prep/make_tokens.py`](../pipeline/zebrafish/data_prep/make_tokens.py)

## Step 6. Write the design table

The script counts the cells of every condition (control and 23 knockouts at 5 stages, 76 conditions) and labels each
condition by the test whose target it is.

```bash
python pipeline/zebrafish/scoring/design_table.py
```

- **Inputs:** `W/data/zscape_1925_lognorm.h5ad` (step 2), `W/splits/v3/tests.csv` (step 4)
- **Outputs:** `W/figure_tables/fig5_a_design.csv` (stored as `source_data/zebrafish/fig5_a_design.csv`)
- **Scripts:** [`pipeline/zebrafish/scoring/design_table.py`](../pipeline/zebrafish/scoring/design_table.py)

## Step 7. Draw Figure 4D

The panel is a grid of 5 stages (rows) by 23 knockouts (columns; 18 single and 5 double). A square is drawn for each of the
71 profiled knockout x stage combinations (12, 16, 22, 15 and 6 per stage). Blue squares are the 15 combinations of the
design "held-out knockout x stage" (test `1_H1xS1`). Orange squares are the 8 combinations of the design "held-out later
stages" (test `7_H4xS2`). A combination that is held out in both designs is split along the diagonal. The schematic beside the
grid in the assembled figure is drawn by hand.

![Figure 4D](img/Figure4/fig4d_design_heldout.png)

```bash
python code/zebrafish/plot_fig4d_design.py
```

The same command also writes the grid in one colour (`panels/Figure4/fig4d_design.pdf`), which is not in the paper, and the
plotted table `fig4d_design.csv`.

- **Inputs:** `source_data/zebrafish/fig5_a_design.csv` (step 6), `source_data/zebrafish/tests.csv` (step 4)
- **Outputs:** `panels/Figure4/fig4d_design_heldout.pdf`
- **Scripts:** [`code/zebrafish/plot_fig4d_design.py`](../code/zebrafish/plot_fig4d_design.py), [`code/zebrafish/zs_common.py`](../code/zebrafish/zs_common.py)

## Step 8. Draw Figure S11A

The panel shows one grid of conditions (control and 23 knockouts by 5 stages) for each of the four held-out designs. Coloured
dots are the held-out targets of the design: test `1_H1xS1` (held-out knockout x stage), `7_H4xS2` (later stages from early
stages), `3_H2xS1` (unseen knockout) and `4_H3xS3` (unseen stage).

![Figure S11A](img/FigureS11/figS11a_designs.png)

```bash
python code/zebrafish/plot_figS11.py a
```

- **Inputs:** `source_data/zebrafish/fig5_a_design.csv` (step 6), `source_data/zebrafish/tests.csv` (step 4)
- **Outputs:** `panels/FigureS11/figS11a_designs.pdf` and `.csv`
- **Scripts:** [`code/zebrafish/plot_figS11.py`](../code/zebrafish/plot_figS11.py)

## Notes

- The Ensembl-to-symbol table of step 1 and the three u values of step 5 are inputs that no script of this repository
  derives.
- The file `zesta.h5ad` does not record which ESM-2 model produced the gene vectors of step 5.
<!-- nav -->
[Contents](README.md) | Previous: [Zebrafish knockout atlas: data and software](4b_00_data_and_software.md) | Next: [Zebrafish knockout atlas: training and predictions of Devo, STATE and CellFlow](4b_02_zebrafish_training_and_predictions.md)
