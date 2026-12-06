<!-- nav -->
[Contents](README.md) | Previous: [Glioblastoma organoids: prediction from diseased starting cells](3_05_glioblastoma_organoids.md) | Next: [Developmental delay of the ASD mutants, measured and predicted](3_07_asd_developmental_delay.md)
# Mouse cortex atlas of ASD mutants: cells, trajectories and condition tables

**Results section:** Development and its diversion by disease in human organoids  
**Paragraph of the main text:** "The glioblastoma organoids lack a matched healthy control within the same study ..."  
**Figures:** none on this page (data preparation for 3E to 3I and S9D)

The glioblastoma organoids have no matched healthy control in the same study. The paper therefore turns to the developing
mouse cortex, where mice with mutations in 11 ASD-associated genes and wild-type mice were profiled at E14.5, P4 and P14
(GEO GSE328363). This page prepares these data for the two tests that follow:
[the developmental delay of the mutants](3_07_asd_developmental_delay.md) (Figure 3E) and
[the ASD condition token](3_08_asd_token_effect.md) (Figure 3F to 3I, S9D). The inputs are the four downloaded Seurat files
and the stage and condition tables of the embryo model (see [data and software](3_00_data_and_software.md)). Steps 1 and 2
export the counts with R. Step 3 adds the three mouse stages to the stage tables. Step 4 writes the cells on the model scale
and the wild-type trajectories. Step 5 writes the disease and gene tokens. All intermediate files are in
`$DEVO_PAPER_WORK/organoid_disease/schwarz2026/` (below: `H/`); the paths are defined once in `modules/schwarz_paths.py`.

## Step 1. Export the counts of the panel genes from the Seurat files

For each of the four Seurat files (`cx_e14`, `cx_p4`, `cx_p14`, `cb_p4`), the R script writes the raw counts of the mouse
orthologs of the 1,925 panel genes, in the gene order of the model, and the cell table. A gene that is absent from a file
is written as 0; 1,921 of the 1,925 genes are present. The ortholog map is
`configs/panel_human_mouse.tsv` (human symbol, mouse symbol).

```bash
Rscript pipeline/organoid_disease/data_prep/convert_panel.R
```

- **Inputs:** `$DEVO_PAPER_DATA/organoid_disease/schwarz2026/GSE328363_<tag>_diet_seurat_RNA_assay.rds`;
  [`pipeline/organoid_disease/configs/panel_human_mouse.tsv`](../pipeline/organoid_disease/configs/panel_human_mouse.tsv)
- **Outputs:** `H/panel/<tag>_panel_counts.mtx` (1,925 genes x cells), `H/panel/<tag>_meta.csv`
- **Scripts:** [`pipeline/organoid_disease/data_prep/convert_panel.R`](../pipeline/organoid_disease/data_prep/convert_panel.R)
- **Resources:** 1 CPU, about 5 min.

## Step 2. Sum pseudobulk counts per animal

For the three cortex files, the R script sums the raw counts over all genes per animal and cell class
(`final_annotation_class`) and per animal over all cells (`ALL`). These pseudobulks are the input of the DESeq2 steps of the
next two pages.

```bash
Rscript pipeline/organoid_disease/data_prep/pseudobulk_all.R
```

- **Inputs:** `$DEVO_PAPER_DATA/organoid_disease/schwarz2026/GSE328363_cx_{e14,p4,p14}_diet_seurat_RNA_assay.rds`
- **Outputs:** `H/pseudobulk/<tag>_{ALL,final_annotation_class}_counts.csv` (genes x groups) and `..._groups.csv`
- **Scripts:** [`pipeline/organoid_disease/data_prep/pseudobulk_all.R`](../pipeline/organoid_disease/data_prep/pseudobulk_all.R)
- **Resources:** 1 CPU, about 2 min.

## Step 3. Add the mouse cortex stages to the stage tables

The script adds rows for E14.5, P4 and P14 to the stage tables of the embryo model. No text embedding is computed: the three
stages use the text row of mouse E13.5 (the last trained mouse stage) and differ only by the position u on the stage axis:
0.76, 0.90 and 1.00 (E13.5 is 0.70; the trained mouse scale advances 0.06 per day before birth; the two postnatal values are
a monotone choice). The script also writes a first disease table with one row per mouse genotype (seeded random directions).
No model of the paper reads these genotype rows; they stay because step 5 starts from this table.

```bash
python pipeline/organoid_disease/data_prep/make_tokens.py
```

- **Inputs:** `GPT_embeddings_stage_alltime.tsv`, `stage_U_label_v2_alltime.tsv` of the embryo section and
  `GPT_embeddings_{disease,growth_factor,drug}.tsv` of the Devo package, in the folder `DEVO_DATASETS_DIR`
- **Outputs:** `H/tables/GPT_embeddings_stage_alltime_schwarz.tsv`, `stage_U_label_v2_alltime_schwarz.tsv`,
  `GPT_embeddings_disease_schwarz.tsv`; `H/genotype_labels.csv`
- **Scripts:** [`pipeline/organoid_disease/data_prep/make_tokens.py`](../pipeline/organoid_disease/data_prep/make_tokens.py),
  [`pipeline/organoid_disease/modules/schwarz_paths.py`](../pipeline/organoid_disease/modules/schwarz_paths.py)

## Step 4. Write the cells on the model scale and the wild-type trajectories

**Cells.** The cortex nuclei of the three stages (183,203 nuclei) are normalized to 10,000 counts per cell over the panel
genes and log1p is applied. **Withheld animals.** One animal per stage and genotype, wild type included, is drawn (seeded
choice among animals with at least 300 nuclei) and is kept out of the trajectories. **Trajectories.** Wild type only, three
frames E14.5, P4, P14: two optimal-transport couplings between consecutive stages (tau_a 0.95, at most 12,000 cells per
stage, solver of `build_disease_ot.solve_pair`); 60,000 trajectories, each from a uniform E14.5 cell and one draw per coupling
row. On every frame the disease is `healthy` and `growth_factor` is `unknown`. A second script writes the mask of the
withheld wild-type animals (1,630 nuclei); these nuclei are the source cells of the token inference.

```bash
bash pipeline/organoid_disease/data_prep/run_build_schwarz.sh
python pipeline/organoid_disease/data_prep/build_wt_heldout_mask.py
```

- **Inputs:** `H/panel/` (step 1); `configs/panel_human_mouse.tsv`; the gene panel (`DEVO_GENE_LIST`)
- **Outputs:** `H/build/cells.npz` (arrays `X`, `tag`, `genotype`, `sample`, `ct`, `cls`, `held`, `sex`),
  `H/build/heldout_animals.json`, `H/build/build_stats.csv`, `H/zarr/schwarz_time.zarr`, `H/build/wt_heldout_mask.npy`
- **Scripts:** [`pipeline/organoid_disease/data_prep/run_build_schwarz.sh`](../pipeline/organoid_disease/data_prep/run_build_schwarz.sh),
  [`pipeline/organoid_disease/data_prep/build_schwarz.py`](../pipeline/organoid_disease/data_prep/build_schwarz.py),
  [`pipeline/organoid_disease/data_prep/build_wt_heldout_mask.py`](../pipeline/organoid_disease/data_prep/build_wt_heldout_mask.py);
  the coupling solver is in [`build_disease_ot.py`](../pipeline/organoid_disease/data_prep/build_disease_ot.py)
- **Resources:** 1 GPU, 8 CPUs, 16 GB, 10 min.

## Step 5. Write the disease and gene tokens

The script writes the disease and drug tables that every mouse cortex model reads. Disease table: the row
`mouse_disease_Autism spectrum disorder` is a copy of the human text embedding of the same label. Drug table: one row
`mouse_drug_<Gene> knockout` per gene, which is the ESM-2 embedding (`facebook/esm2_t33_650M_UR50D`, 1,280 dimensions, mean
over all residues, windows of 1,022 residues) of the reviewed mouse protein, centered on the mean of the 11 genes, scaled
to unit norm and padded with zeros to the 3,072 columns of the drug table. The protein sequences are read from
`configs/esm_mouse.json`. The launcher reads the ESM-2 model from the Hugging Face cache (`HF_HUB_OFFLINE=1`); unset the
variable to download it.

```bash
bash pipeline/organoid_disease/data_prep/run_tokens_v2.sh
```

- **Inputs:** `GPT_embeddings_drug.tsv` of the Devo package (`DEVO_DATASETS_DIR`); `H/tables/GPT_embeddings_disease_schwarz.tsv`
  (step 3); [`pipeline/organoid_disease/configs/esm_mouse.json`](../pipeline/organoid_disease/configs/esm_mouse.json); ESM-2 weights
- **Outputs:** `H/tables/GPT_embeddings_disease_schwarz2.tsv`, `H/tables/GPT_embeddings_drug_schwarz2.tsv`, `H/gene_ko_labels.csv`
- **Scripts:** [`pipeline/organoid_disease/data_prep/run_tokens_v2.sh`](../pipeline/organoid_disease/data_prep/run_tokens_v2.sh),
  [`pipeline/organoid_disease/data_prep/make_tokens_v2.py`](../pipeline/organoid_disease/data_prep/make_tokens_v2.py),
  [`pipeline/organoid_disease/modules/esm_embed.py`](../pipeline/organoid_disease/modules/esm_embed.py)
- **Resources:** 1 GPU, 0.6 GB, 12 s.

## Notes

- Steps 1 and 2 need R with Seurat; the versions of R and Seurat are not recorded.
- Step 5 must run before step 2 of [the ASD condition token](3_08_asd_token_effect.md), which appends rows to the disease
  table that step 5 writes. A new run of step 5 removes those rows.
- The gene tokens of step 5 are in the tables of every mouse cortex model, but the models of the paper are trained on
  wild-type mouse cells and on human pairs only, and the panels of the next two pages do not use a prediction with a gene
  token.
<!-- nav -->
[Contents](README.md) | Previous: [Glioblastoma organoids: prediction from diseased starting cells](3_05_glioblastoma_organoids.md) | Next: [Developmental delay of the ASD mutants, measured and predicted](3_07_asd_developmental_delay.md)
