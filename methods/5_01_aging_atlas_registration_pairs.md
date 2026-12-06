<!-- nav -->
[Contents](README.md) | Previous: [Mouse brain aging: data and software](5_00_data_and_software.md) | Next: [Mouse brain aging: training, rollout and choice of the pairing rule](5_02_aging_training_rollout_pairing_rule.md)
# Mouse brain aging: atlas, registration and training pairs

**Results section:** Devo predicts region-dependent aging of the mouse brain  
**Paragraph of the main text:** "In the preceding sections, each cell was described by its own transcriptome ..."; "Brain aging differs between cell types and between regions ..."; "Most cells of the adult brain keep their identity with age ..."  
**Figures:** 5A, S13A

Each section of the aging atlas comes from another mouse. A model of aging therefore needs pairs of cells between the section
of one age and the section of the next age in the same batch. This page builds these pairs from the downloaded atlas
([data and software](5_00_data_and_software.md)). Steps 1 to 5 build the stores: expression and neighbours, the list of
transitions, the registration of consecutive sections, the split into training mice and held-out mice, and the pairs under three
pairing rules. Step 6 computes checks of the registration and of the pairs that the paper uses; Figure S13A is drawn from these
tables in step 6 of [training, rollout and choice of the pairing rule](5_02_aging_training_rollout_pairing_rule.md). Figure 5A is
a schematic of the design and has no code. The wrapper `bash pipeline/aging/data_prep/aging_1_data.sh 0` runs steps 1 to 5
(the argument is the GPU index).

## Step 1. Build the base store of the atlas

The script normalises the counts of every cell to 10,000 and applies log1p. For every cell it stores the indices of the 48
nearest cells of the same section; their mean expression is the microenvironment of the cell. It writes the ages and the labels
"cell type in subregion" to `meta.json` and checks that every label has an embedding in the tables of the Devo package. A
30-component PCA (200,000 cells of training sections, seed 0) is stored for step 2. A second script computes the mean and the SD
of every gene over the training sections. Step 3 links this file; step 4 computes it again for the held-out mice of the paper,
and the models read that later file.

```bash
python pipeline/aging/data_prep/120_aging_store_prep.py
python pipeline/aging/data_prep/126_aging_latent_basis.py
```

- **Inputs:** `$DEVO_PAPER_DATA/aging/aging_coronal.h5ad`; `$DEVO_PKG/datasets/Bio-Medical-Llama-3-8B_embeddings_{stage,growth_factor}.tsv`
- **Outputs:** `$DEVO_PAPER_WORK/aging/datasets/aging_moscot_npy/{X.npy,xy.npy,nbr_idx.npy,nbr_idx48.npy,meta.parquet,meta.json,moscot_input.h5ad,latent_basis_train.npz}`
- **Scripts:** [`pipeline/aging/data_prep/120_aging_store_prep.py`](../pipeline/aging/data_prep/120_aging_store_prep.py), [`pipeline/aging/data_prep/126_aging_latent_basis.py`](../pipeline/aging/data_prep/126_aging_latent_basis.py), [`pipeline/aging/data_prep/aging_1_data.sh`](../pipeline/aging/data_prep/aging_1_data.sh)

## Step 2. List the transitions between consecutive ages

The script lists the transitions between consecutive ages within each of the two batches, plus the transition from the first to
the last section of each batch. It solves each transition as a moscot SpatioTemporalProblem (alpha 0.5, epsilon 0.01) on
subsamples of at most 8,000 cells per section, in 11 rounds. Step 3 reads from the output only the list of consecutive
transitions (columns `src`, `tgt`, `split`, `kind`). The models of the paper do not use the moscot cell pairs. The step needs
a GPU and the moscot environment.

```bash
DEVO_MOSCOT_GPU=0 DEVO_MOSCOT_MAXN=8000 DEVO_MOSCOT_ROUNDS=11 python pipeline/aging/data_prep/121_aging_moscot_pairs.py
```

- **Inputs:** `$DEVO_PAPER_WORK/aging/datasets/aging_moscot_npy/{meta.json,moscot_input.h5ad}` (step 1)
- **Outputs:** `$DEVO_PAPER_WORK/aging/datasets/aging_moscot_npy/{moscot_pairs.parquet,moscot_diag.csv}`
- **Scripts:** [`pipeline/aging/data_prep/121_aging_moscot_pairs.py`](../pipeline/aging/data_prep/121_aging_moscot_pairs.py)

## Step 3. Register consecutive sections

Consecutive sections come from different mice, so their coordinates must be aligned first. For every consecutive transition, the
script registers the source section to the target section by an affine iterative-closest-point fit. A cell is matched only to
the nearest target cell of the same cell type (10 iterations on 20,000 cells, seed 0, the worst 10% of matches trimmed). The fit
starts at the identity and at the x-mirror; the start with the lower matched distance is kept. No expression enters. The
registrations (`registration.csv`) are used by all later steps. The script also pairs every source cell with the nearest
registered target cell of the same cell type and subregion; steps 4 and 5 replace these pairs.

```bash
OPENBLAS_NUM_THREADS=16 python pipeline/aging/data_prep/133_aging_rawxy_store.py
```

- **Inputs:** `$DEVO_PAPER_WORK/aging/datasets/aging_moscot_npy/` (steps 1 and 2)
- **Outputs:** `$DEVO_PAPER_WORK/aging/datasets/aging_rawxy_ctreg/{registration.csv,pairs.parquet,{train,test}_pairs.parquet,meta.json,meta.parquet}` and index tables; `X.npy`, `xy.npy`, the neighbour tables and the basis are links to step 1
- **Scripts:** [`pipeline/aging/data_prep/133_aging_rawxy_store.py`](../pipeline/aging/data_prep/133_aging_rawxy_store.py)

## Step 4. Hold out five mice

The script builds the store with the held-out mice of the paper (`DEVO_AG_HELD=7,57,46,80,86`). A transition between
consecutive mice of a batch is a test transition when it touches a held-out mouse. The training transitions are the other
consecutive transitions plus three bridges that skip held-out mice (1 to 11, 53 to 61, 75 to 93). The registrations of step 3 are
used again; missing registrations are fitted with the same procedure. The mean and the SD of every gene (the z-score basis of
the latent encoder) are computed on the training mice of this split.

```bash
OPENBLAS_NUM_THREADS=8 DEVO_AG_HELD=7,57,46,80,86 DEVO_AG_TAG=aging_h5_fwd python pipeline/aging/data_prep/140_aging_split_store.py
```

- **Inputs:** `$DEVO_PAPER_WORK/aging/datasets/aging_rawxy_ctreg/` (step 3)
- **Outputs:** `$DEVO_PAPER_WORK/aging/datasets/aging_h5_fwd/{registration.csv,pairs.parquet,{train,test}_pairs.parquet,latent_basis_train.npz,meta.json,meta.parquet}` and index tables
- **Scripts:** [`pipeline/aging/data_prep/140_aging_split_store.py`](../pipeline/aging/data_prep/140_aging_split_store.py)

## Step 5. Pair cells of the same cell type under three pairing rules

For every training transition, each source cell receives a target cell of the same cell type. The brain region is never used.
Three rules give three stores. `fwd`: the nearest registered target cell. `rand`: a random target cell, with every target used
evenly. `ot50`: balanced entropic optimal transport on the registered coordinates within the cell type (cost d^2 / (2 R^2) with
R = 50 um, uniform marginals), rounded to one target per source so that every target is used floor or ceil(n_source / n_target)
times (seeds 0). `ot50` is the pairing of the models of the paper; `fwd` and `rand` are the comparison rules of Figure S13. The
`fwd` store is also the store that inference and scoring read. The step needs a GPU.

```bash
DEVO_CT_SRC=$DEVO_PAPER_WORK/aging/datasets/aging_h5_fwd DEVO_CT_PREFIX=aging_h5ct CUDA_VISIBLE_DEVICES=0 \
  python pipeline/aging/data_prep/143_aging_ctonly_stores.py fwd rand ot50
```

- **Inputs:** `$DEVO_PAPER_WORK/aging/datasets/aging_h5_fwd/` (step 4)
- **Outputs:** `$DEVO_PAPER_WORK/aging/datasets/aging_h5ct_{fwd,rand,ot50}/{train_*.npy,train_pairs.parquet,pairs.parquet,meta.json}`; every other file is a link to step 4. The `ot50` store has 943,700 training pairs and 608,441 test pairs.
- **Scripts:** [`pipeline/aging/data_prep/143_aging_ctonly_stores.py`](../pipeline/aging/data_prep/143_aging_ctonly_stores.py)

## Step 6. Compute the checks of the registration and of the optimal-transport pairs

The script uses the 13 training transitions of the `ot50` store. It writes four tables. (1) Pair links of three transitions
(1 to 11, 61 to 70, 75 to 93; 300 random pairs each and 6,000 background cells per section). (2) Per transition, the fraction of
20,000 source cells whose nearest target cell lies in the same brain region, with the registration and with centring only.
(3) Per transition, the Mantel r between the expression distances of 600 source cells and of their paired targets, against
random targets of the same cell type. (4) Per cell type, the mean cosine between paired source and target expression, against
random targets of the same cell type. One random stream, seed 0.

```bash
python pipeline/aging/scoring/prep_aging_supp_alignment.py
```

- **Inputs:** `$DEVO_PAPER_WORK/aging/datasets/aging_h5ct_ot50/{X.npy,xy.npy,meta.parquet,registration.csv,train_pairs.parquet}` (step 5)
- **Outputs:** `$DEVO_PAPER_WORK/aging/tables/aging/supp_align_{links.npz,registration.csv,mantel.csv,coherence.csv}` (copies in `source_data/aging/`)
- **Scripts:** [`pipeline/aging/scoring/prep_aging_supp_alignment.py`](../pipeline/aging/scoring/prep_aging_supp_alignment.py), [`pipeline/aging/scoring/aging_4_tables.sh`](../pipeline/aging/scoring/aging_4_tables.sh) (wrapper of all table steps of this section)
<!-- nav -->
[Contents](README.md) | Previous: [Mouse brain aging: data and software](5_00_data_and_software.md) | Next: [Mouse brain aging: training, rollout and choice of the pairing rule](5_02_aging_training_rollout_pairing_rule.md)
