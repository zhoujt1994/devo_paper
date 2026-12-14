<!-- nav -->
[Contents](README.md) | Previous: [Embryo atlases: optimal-transport trajectories](2_02_embryo_ot_trajectories.md) | Next: [Embryo model: training of the deployed model and of the ablation arms](2_04_embryo_training.md)
# Embryo model: condition tables and training data

**Results section:** Devo iterates and steers cell-state transitions across embryogenesis  
**Paragraph of the main text:** "We trained Devo on mouse, zebrafish, and human embryos ..."  
**Figures:** 2A (schematic)

The model is conditioned on the stage (as a text embedding and as a continuous developmental coordinate u), on the species and on the cell type label. This page writes the tables that encode these conditions and the two remaining inputs of training. Steps 1 to 3 write the condition tables: the text embeddings, the coordinate u, and the one-hot tables that three ablation arms use in place of the text embeddings. Steps 4 and 5 write a raw-count copy of the trajectory zarr stores of [Embryo atlases: optimal-transport trajectories](2_02_embryo_ot_trajectories.md) (step 2) for the arm with a ZINB loss. Step 6 computes the gene-wise normalisation of the latent model. All outputs are read by [Embryo model: training](2_04_embryo_training.md) and by every inference step.

## Step 1. Write the text embeddings and the first stage coordinate

Two notebooks. [`01d-1.rephrase_stage.ipynb`](../pipeline/embryo/data_prep/notebook/01d-1.rephrase_stage.ipynb) writes a description and a first developmental coordinate per stage label (`gpt-4-turbo`). [`01d-2.GPT_embedding.ipynb`](../pipeline/embryo/data_prep/notebook/01d-2.GPT_embedding.ipynb) embeds every stage, species, cell type, disease and drug label with `text-embedding-3-large` (3,072 dimensions). The table of cell type labels is named `growth_factor`.

```bash
# run pipeline/embryo/data_prep/notebook/01d-1.rephrase_stage.ipynb and 01d-2.GPT_embedding.ipynb
# (working directory $DEVO_PAPER_WORK/embryo/notebook, PYTHONPATH=$DEVO_PKG)
# (OPENAI_API_KEY must be set)
```

- **Inputs:** the stage, species and cell type labels of the metadata tables (step 3 of [Embryo atlases: preprocessing and gene panel](2_01_embryo_atlases_and_gene_panel.md))
- **Outputs:** `$DEVO_PAPER_WORK/embryo/datasets/stage_U_label.tsv`, `GPT_embeddings_{stage,species,growth_factor,disease,drug}.tsv`
- **Scripts:** [`01d-1.rephrase_stage.ipynb`](../pipeline/embryo/data_prep/notebook/01d-1.rephrase_stage.ipynb), [`01d-2.GPT_embedding.ipynb`](../pipeline/embryo/data_prep/notebook/01d-2.GPT_embedding.ipynb)

## Step 2. Build the developmental coordinate u

`regenerate_stage_U.py` replaces the first coordinate by a strictly monotonic axis that is anchored at the same milestones in the three species: per species, u is a piecewise linear function of the embryonic day or of the hours post fertilization between anchor points that are listed in the script (for example gastrulation begins at 0.20 to 0.25, early somitogenesis is 0.35 to 0.42). Only the row labels of the input table are used. `make_alltime_stage_tables.py` then adds the two stage labels that the trajectory zarr store uses for mouse E8.5a and E8.5b (`embryonic day 8.5`, `embryonic day 8.55`): both get u = 0.38 and a copy of the embedding row `mouse_embryonic day 8.5a`.

```bash
python pipeline/embryo/data_prep/regenerate_stage_U.py
python pipeline/embryo/data_prep/make_alltime_stage_tables.py
```

- **Inputs:** `$DEVO_PAPER_WORK/embryo/datasets/stage_U_label.tsv`, `GPT_embeddings_stage.tsv`
- **Outputs:** `$DEVO_PAPER_WORK/embryo/datasets/stage_U_label_v2.tsv` (124 labels); `stage_U_label_v2_alltime.tsv` and `GPT_embeddings_stage_alltime.tsv` (126 rows), the two stage tables of training and inference
- **Scripts:** [`pipeline/embryo/data_prep/regenerate_stage_U.py`](../pipeline/embryo/data_prep/regenerate_stage_U.py), [`pipeline/embryo/data_prep/make_alltime_stage_tables.py`](../pipeline/embryo/data_prep/make_alltime_stage_tables.py)
- **Resources:** CPU, seconds

## Step 3. Write the one-hot tables

For the stage, species and cell type tables, the script writes a table with the same labels and 3,072 columns in which row i is 1 in column i and 0 elsewhere. The ablation arms `stage1h`, `species1h` and `gf1h` read these tables in place of the text embeddings, in training and in inference.

```bash
python pipeline/embryo/data_prep/make_onehot_tables.py
```

- **Inputs:** `$DEVO_PAPER_WORK/embryo/datasets/GPT_embeddings_{stage,species,growth_factor}.tsv`
- **Outputs:** `$DEVO_PAPER_WORK/embryo/datasets/onehot_embeddings_{stage,species,growth_factor}.tsv`
- **Scripts:** [`pipeline/embryo/data_prep/make_onehot_tables.py`](../pipeline/embryo/data_prep/make_onehot_tables.py)
- **Resources:** CPU, seconds

## Step 4. Map gene identifiers to the panel

The raw stage files carry Ensembl identifiers. The script writes the maps from mouse and zebrafish Ensembl identifiers to the columns of the 1,925-gene panel, through gene symbols (mygene for zebrafish, a stored table for mouse) and human orthologs (`HOM_AllOrganism.rpt`).

```bash
python pipeline/embryo/data_prep/build_gene_mappings.py
```

- **Inputs:** `$DEVO_PAPER_WORK/embryo/datasets/HOM_AllOrganism.rpt`, `filtered_genes.npy`, the gene identifiers of one raw mouse and one raw zebrafish stage file; [`pipeline/embryo/configs/ensembl_to_symbol_mouse.json`](../pipeline/embryo/configs/ensembl_to_symbol_mouse.json)
- **Outputs:** `$DEVO_PAPER_WORK/embryo/gene_maps/{mouse,zebrafish}_ensembl_to_filt1925.json` and three intermediate maps
- **Scripts:** [`pipeline/embryo/data_prep/build_gene_mappings.py`](../pipeline/embryo/data_prep/build_gene_mappings.py)

## Step 5. Write the raw-count copy of the trajectory zarr stores

The arm `zinb_ctrl_fx` has a ZINB loss on raw counts. The trajectory zarr store keeps neither raw counts nor a cell index, so `build_rawcount_otv4_zarr.py` matches every frame to its cell by a hash of the processed vector (ties are resolved by exact comparison) and writes the raw counts of that cell, summed over the genes that map to the same panel gene. The array is uint16 when no count exceeds 65,535 (zebrafish, human) and uint32 otherwise (mouse). The script stops if a raw matrix holds a negative or non-integer value. The launcher then calls `add_split_to_rawcount.py`, which copies the array `split` from the source zarr store; without it the data loader cannot restrict training to the training stages.

```bash
bash pipeline/embryo/data_prep/run_rawcount_alltime.sh           # three species
bash pipeline/embryo/data_prep/run_rawcount_alltime.sh mouse     # one species
```

- **Inputs:** `$DEVO_PAPER_WORK/embryo/zarr/`; raw and processed stage files; the maps of step 4
- **Outputs:** `$DEVO_PAPER_WORK/embryo/zarr_rawcount/devo_{mouse,zebrafish,human}_ot_alltime_data.zarr`
- **Scripts:** [`pipeline/embryo/data_prep/run_rawcount_alltime.sh`](../pipeline/embryo/data_prep/run_rawcount_alltime.sh), [`pipeline/embryo/data_prep/build_rawcount_otv4_zarr.py`](../pipeline/embryo/data_prep/build_rawcount_otv4_zarr.py), [`pipeline/embryo/data_prep/add_split_to_rawcount.py`](../pipeline/embryo/data_prep/add_split_to_rawcount.py)
- **Resources:** 8 CPUs; human: 9 min 30 s, peak memory 45 GB; 200 GB requested per species

## Step 6. Compute the normalisation of the latent model

The deployed model standardises every gene with a mean and a standard deviation before its learned encoder. The script computes both, and 200 principal axes, over cells of the training stages of the three zarr stores: the first 4,000 trajectories per species, at most 60,000 cells per species, generator seed 0. The learned encoder and decoder do not use the principal axes.

```bash
python pipeline/embryo/data_prep/build_basis_embryo.py
```

- **Inputs:** `$DEVO_PAPER_WORK/embryo/zarr/devo_{mouse,zebrafish,human}_ot_alltime_data.zarr`
- **Outputs:** `$DEVO_PAPER_WORK/embryo/latent/basis_embryo_train.npz` (`mean`, `sd`, `V`, `sv`)
- **Scripts:** [`pipeline/embryo/data_prep/build_basis_embryo.py`](../pipeline/embryo/data_prep/build_basis_embryo.py)
- **Resources:** CPU, 2 min, 1 GB

## Notes

- Step 1 calls an external service. A new call can return other stage descriptions and embeddings.
- Step 4 needs network access for the mygene query. No script of this repository writes `ensembl_to_symbol_mouse.json`.
- In the raw-count store of step 5 the mouse frames of E8.5a and E8.5b stay zero, because their stage labels (`embryonic day 8.5`, `embryonic day 8.55`) are not in the label table of the script; the script prints a warning. Neither stage is a training stage (E8.5a is held out, E8.5b is excluded), and inference reads the processed stage files.
<!-- nav -->
[Contents](README.md) | Previous: [Embryo atlases: optimal-transport trajectories](2_02_embryo_ot_trajectories.md) | Next: [Embryo model: training of the deployed model and of the ablation arms](2_04_embryo_training.md)
