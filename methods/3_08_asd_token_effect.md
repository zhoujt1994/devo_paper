<!-- nav -->
[Contents](README.md) | Previous: [Developmental delay of the ASD mutants, measured and predicted](3_07_asd_developmental_delay.md) | Next: [Morphogen screen: data and software](4a_00_data_and_software.md)
# The ASD condition token: predicted effect, controls and interpretation

**Results section:** Development and its diversion by disease in human organoids  
**Paragraph of the main text:** "We then asked whether the effect of ASD can be learned as an explicit condition in one system and transferred to another ..."; "Two controls test the specificity of this agreement ..."; "To interpret the predicted effect, we ranked genes by the change induced by the ASD token ..."  
**Figures:** 3F, 3G, 3H, 3I, S9D

The question is whether a disease effect that is learned as a condition in human organoids transfers to the mouse cortex.
An ASD token is trained on human organoids with knockouts of ASD-associated genes (Li et al. 2023), paired with control
cells of the same sequencing lane, in a model that is also trained on wild-type mouse cortex. The token is then applied to
wild-type mouse cells, and its effect is compared with the measured effect of 11 mouse mutants. The inputs are the disease
atlas ([organoid atlases](3_01_organoid_atlases_and_trajectories.md), [glioblastoma page](3_05_glioblastoma_organoids.md)
steps 1 and 2) and the cells, trajectories and tables of [the mouse cortex data page](3_06_asd_mouse_cortex_data.md) (below,
`H/` is `$DEVO_PAPER_WORK/organoid_disease/schwarz2026/`). Steps 1 and 2 build the human pairs of the ASD token and of three
control tokens (mock, schizophrenia, Pitt-Hopkins syndrome). Steps 3 to 5 train the token models and apply the tokens.
Steps 6 and 7 compute the measured effects in mouse and in the organoids. Step 8 collects the tables, and steps 9 to 11 draw
the panels.

## Step 1. Build healthy-to-disease pairs of the human disease atlas

For every disease of the build and every publication with a healthy control of the same study, the healthy and the disease
cells (training split, at most 20,000 per side) are embedded by a PCA of the merged matrix, without batch correction, and
coupled with moscot (epsilon 0.005, tau_a 0.95, tau_b 0.99995; low rank 2,000 when both sides exceed 2,500 cells). A pair is
a uniformly drawn healthy cell and one draw from its coupling row. The build holds 8 diseases with 55,000 pairs each
(440,000 pairs). For "Autism spectrum disorder" (Li 2023: Control2 cells to 36 knockouts) the coupling is solved inside each
sequencing lane (`--lane_split`). Other arguments of the launcher: `--holdout_donors`, `--stage_mode realday`,
`--age_override "Wang, 2020=52;Notaras, 2022=40"`, `--chunk_rows 64`. Every solve is cached.

```bash
bash pipeline/organoid_disease/data_prep/run_ot_build_v3C.sh
```

- **Inputs:** `$DEVO_PAPER_WORK/organoid_disease/atlases/disease_atlas_processed.h5ad`, `disease_atlas_meta.csv`,
  `splits_disease_atlas.npz`; stage tables `GPT_embeddings_stage_alltime.tsv`, `stage_U_label_v2_alltime.tsv`
- **Outputs:** in `$DEVO_PAPER_WORK/organoid_disease/disease/`: `disease_v3C_trainset.zarr` (arrays `video` [n, 2, 1925],
  `stage`, `species`, `drug`, `disease`, `growth_factor`, `real_cell_type`), `disease_v3C_trainset.zarr.holdout_donors.json`,
  `disease_v3C_cache/`, `disease_v3C_trainset_build_stats.csv`
- **Scripts:** [`pipeline/organoid_disease/data_prep/run_ot_build_v3C.sh`](../pipeline/organoid_disease/data_prep/run_ot_build_v3C.sh),
  [`pipeline/organoid_disease/data_prep/build_disease_ot.py`](../pipeline/organoid_disease/data_prep/build_disease_ot.py),
  [`pipeline/organoid_disease/modules/disease_common.py`](../pipeline/organoid_disease/modules/disease_common.py)
- **Resources:** 1 GPU, 18 GB, 5 min for the 18 solves; 26 GB and 3 min for writing the zarr.

## Step 2. Select the human pairs of the ASD token and of the control tokens

Three scripts write one zarr of 55,000 pairs per token. **ASD:** the rows of step 1 whose target is "Autism spectrum
disorder" (Control2 cell to knockout cell at organoid day 120). **Schizophrenia and Pitt-Hopkins syndrome:** the rows of
step 1 of these two diseases; the script appends a mouse row for each token (a copy of the human row) to the disease table.
**Mock:** a Control2 cell paired with another Control2 cell of the same lane (training split), labelled healthy to mock; the
mock label uses the text row of a disease without training pairs ("Myotonic dystrophy"), copied to a mouse row. The mock
token is trained in the context of the ASD token (same study, same day) without any knockout.

```bash
python pipeline/organoid_disease/data_prep/build_human_asd_subset.py
python pipeline/organoid_disease/data_prep/build_human_control_subsets.py
python pipeline/organoid_disease/data_prep/build_sham_subset.py
```

- **Inputs:** `disease_v3C_trainset.zarr` (step 1); for the mock pairs the processed disease atlas and
  `splits_disease_atlas.npz`; `H/tables/GPT_embeddings_disease_schwarz2.tsv` (step 5 of
  [the mouse cortex data page](3_06_asd_mouse_cortex_data.md))
- **Outputs:** `H/zarr/schwarz2_humanASD.zarr`, `schwarz2_humanSCZ.zarr`, `schwarz2_humanPTHS.zarr`, `schwarz2_humanSHAM.zarr`;
  3 rows added to `GPT_embeddings_disease_schwarz2.tsv`
- **Scripts:** [`build_human_asd_subset.py`](../pipeline/organoid_disease/data_prep/build_human_asd_subset.py),
  [`build_human_control_subsets.py`](../pipeline/organoid_disease/data_prep/build_human_control_subsets.py),
  [`build_sham_subset.py`](../pipeline/organoid_disease/data_prep/build_sham_subset.py) (all in `pipeline/organoid_disease/data_prep/`)

## Step 3. Train the ASD token model

The gene-space embryo model (step 30,000) is trained for 20,000 more steps on a mixture of the wild-type mouse trajectories
(weight 0.5) and the human ASD pairs (weight 0.5): data option `schwarz2_xsp`, seeds 42, 1, 2, learning rate 1e-5, with the
settings of step 2 of [developmental delay](3_07_asd_developmental_delay.md). The ASD token is seen with human cells only. No
mouse mutant cell is used. The mouse row of the token is a copy of the human row.

```bash
VAR=xsp SEED=42 SAVE=5000 bash pipeline/organoid_disease/training/run_schwarz2_train.sh      # also SEED=1 and SEED=2
```

- **Inputs:** `H/zarr/schwarz_time.zarr` and the tables of [the mouse cortex data page](3_06_asd_mouse_cortex_data.md);
  `H/zarr/schwarz2_humanASD.zarr` (step 2); the embryo checkpoint
- **Outputs:** `$DEVO_PAPER_WORK/organoid_disease/checkpoints/v2u_schw2_xsp_s<seed>/model_step050000.pt`
- **Scripts:** [`pipeline/organoid_disease/training/run_schwarz2_train.sh`](../pipeline/organoid_disease/training/run_schwarz2_train.sh),
  [`train_organoid_arm.sh`](../pipeline/organoid_disease/training/train_organoid_arm.sh),
  [`train_otv4_ar_organoid.py`](../pipeline/organoid_disease/training/train_otv4_ar_organoid.py)
- **Resources:** 1 GPU, 8 CPUs, 18 GB, 15 min per seed.

## Step 4. Apply the ASD token to wild-type mouse cells

At each stage, the source cells are at most 2,000 nuclei of the withheld wild-type animal (seeded draw). They are generated
from stage t to the same stage t with the target token `healthy` and with the target token Autism, with the same sampler
seed (the same sampling noise) and 100 flow-matching steps; `growth_factor` is `unknown`. The predicted ASD effect is the
difference between the two population means. The script also generates with the gene tokens and over time; the panels use
only the rows `healthy` and `autism_only` of the first kind.

```bash
NAME=v2u_schw2_xsp_s42 bash pipeline/organoid_disease/inference/run_schwarz2_gen.sh      # also _s1 and _s2
```

- **Inputs:** checkpoint of step 3; `H/build/cells.npz`, `H/build/wt_heldout_mask.npy`, `H/gene_ko_labels.csv` and the tables
  of [the mouse cortex data page](3_06_asd_mouse_cortex_data.md)
- **Outputs:** `H/preds2/v2u_schw2_xsp_s<seed>_step050000.npz` (population mean of the generated cells and of the source
  cells per call)
- **Scripts:** [`pipeline/organoid_disease/inference/run_schwarz2_gen.sh`](../pipeline/organoid_disease/inference/run_schwarz2_gen.sh),
  [`pipeline/organoid_disease/inference/gen_schwarz2.py`](../pipeline/organoid_disease/inference/gen_schwarz2.py)
- **Resources:** 1 GPU, 8 CPUs, 2 GB, 16 min per seed.

## Step 5. Train and apply the control tokens

For each control token and seed, the launcher trains the model of step 3 with the pairs of the control token in place of
the ASD pairs (data option `schwarz2_xsp<TAG>`) and then applies the token as in step 4: the same wild-type nuclei are
generated twice, with `healthy` and with the named token.

```bash
TAG=SCZ  DIS="Schizophrenia"         SEED=42 bash pipeline/organoid_disease/inference/run_xdis.sh
TAG=PTHS DIS="Pitt-hopkins syndrome" SEED=42 bash pipeline/organoid_disease/inference/run_xdis.sh
TAG=SHAM DIS="Myotonic dystrophy"    SEED=42 bash pipeline/organoid_disease/inference/run_xdis.sh     # mock token; repeat all three for SEED=1 and SEED=2
```

- **Inputs:** zarrs of step 2 and `schwarz_time.zarr`; disease table with the rows of step 2; the embryo checkpoint;
  `cells.npz`, `wt_heldout_mask.npy`
- **Outputs:** `$DEVO_PAPER_WORK/organoid_disease/checkpoints/v2u_schw2_xsp<TAG>_s<seed>/model_step050000.pt`;
  `H/preds2x/xsp<TAG>_s<seed>.npz`
- **Scripts:** [`pipeline/organoid_disease/inference/run_xdis.sh`](../pipeline/organoid_disease/inference/run_xdis.sh),
  [`pipeline/organoid_disease/inference/gen_xdis.py`](../pipeline/organoid_disease/inference/gen_xdis.py), with the training
  scripts of step 3
- **Resources:** 1 GPU, 8 CPUs, 12 GB, 16 min per token and seed.

## Step 6. Measure the effect of each mouse genotype with DESeq2

For each stage and genotype, the script tests the mutant animals against the wild-type animals with DESeq2 on animal
pseudobulks (animals with at least 20 cells), per cell class and over all cells. The design is `~sex + arm` when both arms
hold both sexes, otherwise `~arm`. The panels use only the tables of all cells (`<stage>__<genotype>__ALL.csv`). The script
also writes a label-swap null and a split-half comparison for each unit.

```bash
for TAG in cx_e14 cx_p4 cx_p14; do for GENO in Ash1l Bckdk Cul3 Hnrnpu Kdm6b Kmt5b Ptchd1 Setd5 Trip12 Usp7 Wac; do
  TAG=$TAG GENO=$GENO bash pipeline/organoid_disease/data_prep/run_schwarz_deseq.sh
done; done
```

- **Inputs:** `H/pseudobulk/` (step 2 of [the mouse cortex data page](3_06_asd_mouse_cortex_data.md));
  `configs/panel_human_mouse.tsv`
- **Outputs:** `H/deseq_results/<stage>__<genotype>__<class>.csv`; `H/deseq_parts/`
- **Scripts:** [`pipeline/organoid_disease/data_prep/run_schwarz_deseq.sh`](../pipeline/organoid_disease/data_prep/run_schwarz_deseq.sh),
  [`pipeline/organoid_disease/data_prep/schwarz_deseq.py`](../pipeline/organoid_disease/data_prep/schwarz_deseq.py),
  [`pipeline/organoid_disease/modules/deseq_util.py`](../pipeline/organoid_disease/modules/deseq_util.py)
- **Resources:** 8 CPUs, 1.3 GB, 3 min per stage and genotype.

## Step 7. Measure the effect of the knockouts in the human organoids with DESeq2

In each sequencing lane of Li 2023, the cells of all knockouts are summed to one pseudobulk and the control cells to
another. Lanes with at least 100 control cells and at least 100 knockout cells are kept. The design is `~lane + arm` and the
contrast is knockout over control. This table is the "Organoid ASD" effect of the panels.

```bash
python pipeline/organoid_disease/data_prep/asd_deseq_human_lanes_paired.py
```

- **Inputs:** `$DEVO_PAPER_WORK/organoid_disease/disease/disease_pseudobulk.h5ad` (step 2 of the
  [glioblastoma page](3_05_glioblastoma_organoids.md)); `configs/panel_human_mouse.tsv`
- **Outputs:** `$DEVO_PAPER_WORK/organoid_disease/disease/deseq_results/Autism_lanes_paired_min100__ALL.csv` (13,451 genes)
- **Scripts:** [`pipeline/organoid_disease/data_prep/asd_deseq_human_lanes_paired.py`](../pipeline/organoid_disease/data_prep/asd_deseq_human_lanes_paired.py)

## Step 8. Collect the tables of the ASD panels

The script writes the folder that the panel script reads: the panel map, the list of the 11 genotypes, the mouse DESeq2
tables of all cells and the human table restricted to the panel genes, copies of the token effects of steps 4 and 5, and the
radial glia-to-neuron axis. The axis is the mean expression of the wild-type cortical-plate neurons (1,565 nuclei) minus the
mean expression of the wild-type radial glia (594 nuclei) at E14.5, per panel gene.

```bash
python pipeline/organoid_disease/scoring/reduce_asd_inputs.py        # default output folder: source_data/organoid_disease/asd
```

- **Inputs:** `H/build/cells.npz`; `H/deseq_results/` (step 6); `Autism_lanes_paired_min100__ALL.csv` (step 7); `H/preds2/`
  (step 4); `H/preds2x/` (step 5); `configs/panel_human_mouse.tsv`
- **Outputs:** `source_data/organoid_disease/asd/`: `panel_human_mouse.tsv`, `mouse_genotypes.txt`, `mouse_cortex_axis.csv`,
  `mouse_deseq/` (33 tables), `organoid_asd_deseq_paired.csv`, `token_effects/` (12 files)
- **Scripts:** [`pipeline/organoid_disease/scoring/reduce_asd_inputs.py`](../pipeline/organoid_disease/scoring/reduce_asd_inputs.py)
- **Resources:** 1 CPU, about 1 min, less than 4 GB.

## Step 9. Draw Figures 3F, 3G and 3I

One script draws all ASD panels. The tested genes of a stage are the panel genes with adjusted P < 0.05 in at least two
mouse genotypes at that stage and a finite fold change in all genotypes (208 genes at E14.5). **3F:** per gene at E14.5, the
effect of the Devo ASD token and the effect in the human organoids (each z-scored over the genes) against the mouse ASD
effect (DESeq2 log2 fold change, mean of 11 genotypes). **3G** (right axes of the second file): Pearson r over the tested
genes between the effect of each mouse genotype and the three-seed mean effect of each token (ASD, Mock, SCZ, PTHS) or the
organoid effect; one dot per genotype (n = 11). **3I** (left axes): Pearson r between each effect and the radial
glia-to-neuron axis; dots are genotypes (Mouse ASD, n = 11) or training seeds (tokens, n = 3); Organoid ASD is one value.
Bars show the mean and error bars the s.e.m. The script writes these files and `asd_metrics.csv` before it reads the gene
sets of step 10.

![Figure 3F](img/Figure3/fig3f_asd_scatter.png)

![Figures 3G and 3I](img/Figure3/fig3gi_asd_r_and_axis.png)

```bash
python code/organoid_disease/plot_fig3fghi_asd.py
```

- **Inputs:** `source_data/organoid_disease/asd/` (step 8)
- **Outputs:** `panels/Figure3/fig3f_asd_scatter.pdf`, `fig3gi_asd_r_and_axis.pdf`, `asd_metrics.csv`
- **Scripts:** [`code/organoid_disease/plot_fig3fghi_asd.py`](../code/organoid_disease/plot_fig3fghi_asd.py)

## Step 10. Draw Figure 3H

Figure 3H shows the preranked gene-set enrichment of the Devo ASD effect at E14.5 (GO Biological Process 2023, set size 15
to 500, 1,000 permutations, seed 0). The four sets with the lowest and the four with the highest normalized enrichment score
are drawn; sets whose name contains "Kidney" or "Renal" are not drawn. No set has FDR < 0.05 (minimum FDR 0.218). The gene
set library is not in this repository. Download it once (1.4 MB, 5,406 gene sets), then run the script of step 9 again; it
needs gseapy (tested with 1.3.1).

![Figure 3H](img/Figure3/fig3h_gsea.png)

```bash
curl -L -o source_data/organoid_disease/asd/GO_Biological_Process_2023.gmt \
  "https://maayanlab.cloud/Enrichr/geneSetLibrary?mode=text&libraryName=GO_Biological_Process_2023"
sha256sum source_data/organoid_disease/asd/GO_Biological_Process_2023.gmt
# expected: 4be7e1b5ed62ab3a8a4837743fa8c9520fc572c5d28dcad8478ed136189908b9
python code/organoid_disease/plot_fig3fghi_asd.py
```

- **Inputs:** `source_data/organoid_disease/asd/` (step 8) and the downloaded `GO_Biological_Process_2023.gmt`
- **Outputs:** `panels/Figure3/fig3h_gsea.pdf`, `asd_gsea_devo.csv` (term, normalized enrichment score, FDR)
- **Scripts:** [`code/organoid_disease/plot_fig3fghi_asd.py`](../code/organoid_disease/plot_fig3fghi_asd.py)

## Step 11. Draw Figure S9D

The same command writes a file with two rows and three columns (E14.5, P4, P14). Figure S9D is the upper row at P4 (260
tested genes) and P14 (33 tested genes): Pearson r between each effect and the radial glia-to-neuron axis. Dots are mouse
genotypes (Mouse ASD, n = 11) or training seeds (ASD, Mock, SCZ and PTHS tokens, n = 3); Organoid ASD is one value. Bars show
the mean and error bars the s.e.m.

![Figure S9D](img/FigureS9/figS9d_asd_axis_stages.png)

```bash
python code/organoid_disease/plot_fig3fghi_asd.py
```

- **Inputs:** `source_data/organoid_disease/asd/` (step 8)
- **Outputs:** `panels/FigureS9/figS9d_asd_axis_stages.pdf`
- **Scripts:** [`code/organoid_disease/plot_fig3fghi_asd.py`](../code/organoid_disease/plot_fig3fghi_asd.py)

## Notes

- `splits_disease_atlas.npz` (cell names of the train, val and test split of the disease atlas) is read by steps 1 and 2.
  No script of this repository writes it.
- Order: step 5 of [the mouse cortex data page](3_06_asd_mouse_cortex_data.md) must run before step 2, which appends rows to
  the disease table.
- Steps 1, 3, 4 and 5 need a GPU. Set `JAX_PLATFORMS=cpu` to solve the couplings of step 1 on CPUs (about 25 min per large
  group).
<!-- nav -->
[Contents](README.md) | Previous: [Developmental delay of the ASD mutants, measured and predicted](3_07_asd_developmental_delay.md) | Next: [Morphogen screen: data and software](4a_00_data_and_software.md)
