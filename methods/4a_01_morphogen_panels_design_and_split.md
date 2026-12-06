<!-- nav -->
[Contents](README.md) | Previous: [Morphogen screen: data and software](4a_00_data_and_software.md) | Next: [Morphogen screen: held-out cocktails of the deployed split](4a_02_morphogen_heldout_combinations.md)
# Morphogen screen: gene panels, design and deployed split

**Results section:** Devo predicts the response to untested morphogen combinations  
**Paragraph of the main text:** "We trained Devo on a combinatorial morphogen screen in iPSC-derived induced neurons ..."  
**Figures:** 4A, S10A

The paper asks whether Devo predicts the response of induced neurons to morphogen cocktails that were not measured. This
page prepares everything that the later pages share. The inputs are the raw counts and the metadata table of the screen and
three files of other parts of the repository (see [data and software](4a_00_data_and_software.md)). Steps 1 to 3 describe
the design of the screen: a 2,000-gene panel, the perturbation strength of every cocktail, and Figure S10A. Steps 4 to 6
build the inputs of the models: the 1,980-gene panel, the condition table that encodes a cocktail by its doses, and the
train and test zarr of the deployed split (55 training cocktails, 99 held-out cocktails). Figure 4A is a schematic of the
design that was drawn by hand; no code produces it.

## Step 1. Select the 2,000-gene panel of the screen and build its expression matrix

`build_morphogen_panel2000.py` selects 2,000 genes from the raw counts. Marker genes of a fixed list are included first. The
other places are filled with the genes that respond most strongly to the cocktails (Welch t statistic of each cocktail
against the control of the same induction background; the thresholds are in the script). `build_morphogen_zarr_panel2000.py`
subsets the raw counts to this panel, scales every cell to 10,000 counts over the panel, applies log1p and writes the matrix
(711,338 cells x 2,000 genes). This panel is used only for the strength table of step 2. The second script then also writes
a train and a test zarr on this panel that the paper does not use; to build only the matrix, stop the script after the line
`wrote ...processed.h5ad`.

```bash
python pipeline/morphogen/data_prep/build_morphogen_panel2000.py
python pipeline/morphogen/data_prep/build_morphogen_zarr_panel2000.py
```

- **Inputs:** `$DEVO_PAPER_DATA/morphogen/induced_neurons_morph.h5ad`, `morphogen_adata_meta.csv`
- **Outputs:** `$DEVO_PAPER_WORK/morphogen/datasets/morphogen_panel2000.npy`, `morphogen_panel2000.csv`,
  `morphogen_adata_panel2000_processed.h5ad`
- **Scripts:** [`pipeline/morphogen/data_prep/build_morphogen_panel2000.py`](../pipeline/morphogen/data_prep/build_morphogen_panel2000.py),
  [`pipeline/morphogen/data_prep/build_morphogen_zarr_panel2000.py`](../pipeline/morphogen/data_prep/build_morphogen_zarr_panel2000.py),
  [`pipeline/morphogen/lib/mpaths.py`](../pipeline/morphogen/lib/mpaths.py)
- **Resources:** panel selection: 16 CPUs, 120 GB requested, 61 s

## Step 2. Compute the perturbation strength of every cocktail

For every (cocktail, plate) group the script computes the mean, the variance summed over genes and the number of cells on
the matrix of step 1. The strength of a cocktail on one plate is
`sqrt(max(0, |m_c - m_0|² - s_c²/n_c - s_0²/n_0))`. `m_c` and `m_0` are the mean log1p expression of the cocktail and of the
control cells of the same plate, `n` is the number of cells and `s²` is the summed variance. The two subtracted terms are the
expected sampling noise. Plates of one induction background are averaged with the number of cells as weight. The table has
one row per (cocktail, induction background). A cocktail on plate p2, which has no control cells, has no strength.

```bash
python pipeline/morphogen/data_prep/panel_a_strength_table.py
```

- **Inputs:** `morphogen_adata_panel2000_processed.h5ad` (step 1), `morphogen_adata_meta.csv`
- **Outputs:** `$DEVO_PAPER_WORK/morphogen/design/panel_a_strength.csv` (in the repository:
  `source_data/morphogen/design/panel_a_strength.csv`), `panel_a_strength_per_plate.csv`, `panel_a_group_means.npz`
- **Scripts:** [`pipeline/morphogen/data_prep/panel_a_strength_table.py`](../pipeline/morphogen/data_prep/panel_a_strength_table.py)
- **Resources:** 8 s

## Step 3. Draw Figure S10A

The panel shows two matrices, iGlut neurons (NGN2 induction, top) and iGABA neurons (ASCL1 induction, bottom). Rows are doses
of BMP4 or SHH. Columns are the dose combinations of CHIR, XAV, FGF8 and RA that the screen contains. Each matrix cell holds
one cocktail. Blue: the cocktail is in training. Grey: the cocktail is held out and scored. Hatched: no paired data in this
background (the cocktail was not applied there, or its plate has no control cells). The red box marks the cocktails with only
SHH and FGF8, which the split always holds out. The area of the inner square grows linearly with the perturbation strength
(scale 0 to 26). Of the 206 cocktails, 154 have control cells on the same plate in at least one background; the split uses
these 154 cocktails. The script computes the split with the function `train_split` of `design_grid.py`, which is the rule of
step 6.

![Figure S10A](img/FigureS10/figS10a_design.png)

```bash
python code/morphogen/plot_figS10a_design.py
```

- **Inputs:** `source_data/morphogen/design/panel_a_strength.csv` (step 2; columns `cocktail`, `background`, `n_cells`,
  `strength`)
- **Outputs:** `panels/FigureS10/figS10a_design.pdf`
- **Scripts:** [`code/morphogen/plot_figS10a_design.py`](../code/morphogen/plot_figS10a_design.py),
  [`code/morphogen/design_grid.py`](../code/morphogen/design_grid.py) (cocktail parser, split rule, layout of the matrix),
  [`code/morphogen/design_style.py`](../code/morphogen/design_style.py) (fonts and colours; Helvetica must be installed)

## Step 4. Build the 1,980-gene panel of the models

The panel of the morphogen models is the 1,925 genes of the embryo model in their channel order, followed by 55 marker genes
that are present in the screen. The 55 genes are the genes of the fixed marker list of step 1 that the 1,925-gene panel does
not contain, in alphabetical order. The list and its sources are in the script.

```bash
python pipeline/morphogen/data_prep/build_panel1980.py
```

- **Inputs:** `$DEVO_PAPER_WORK/morphogen/datasets/filtered_genes.npy` (panel of the embryo model, see
  [data and software](4a_00_data_and_software.md)), raw counts (gene names)
- **Outputs:** `$DEVO_PAPER_WORK/morphogen/datasets/morphogen_panel1980.npy`, `morphogen_panel1980.csv`
- **Scripts:** [`pipeline/morphogen/data_prep/build_panel1980.py`](../pipeline/morphogen/data_prep/build_panel1980.py)
- **Resources:** 11 s

## Step 5. Build the condition table with numeric dose features

A cocktail enters Devo as one row of a condition table. The script writes a table with the index and the shape (802 rows x
3,072 columns) of the text-embedding table of the Devo project. A cocktail row holds numeric dose features in its first
dimensions (the dose block) and zeros elsewhere. Per factor these are: presence (0 or 1), `s = log1p(dose) / log1p(largest dose of the
factor)`, `s²`, and a one-hot code of the dose level. A row of another label holds a seeded random projection of its text
embedding in the remaining dimensions. Every row has unit norm. All Devo launchers pass this table as `DEVO_GF_EMBED_PATH`.

```bash
python pipeline/morphogen/data_prep/build_gf_dose_embeddings.py
```

- **Inputs:** `$DEVO_PAPER_WORK/morphogen/datasets/GPT_embeddings_growth_factor.tsv` (see
  [data and software](4a_00_data_and_software.md))
- **Outputs:** `$DEVO_PAPER_WORK/morphogen/datasets/DOSE_embeddings_growth_factor.tsv`
- **Scripts:** [`pipeline/morphogen/data_prep/build_gf_dose_embeddings.py`](../pipeline/morphogen/data_prep/build_gf_dose_embeddings.py)
- **Resources:** 4 s

## Step 6. Build the expression matrix and the zarrs of the deployed split

The script subsets the raw counts to the 1,980-gene panel, scales each cell to 10,000 counts over the first 1,925 channels
and applies log1p. Plates p1, p3, p4 and p5 are kept. The split is `train_v3` of `lib/panel_a_design_matrix.py`: the control
and every single-factor cocktail are in training; the 16 cocktails with only SHH and FGF8 are held out; the other training
cocktails, up to 55 in total, are drawn with seed 0 from the remaining combinations, allocated across the SHH dose levels.
The other 99 cocktails are held out. The training zarr has 800 pairs per (cocktail, plate) group (control cell and treated
cell of the same plate, drawn with replacement, seed 0). The test zarr has at most 400 distinct treated cells per held-out
group, each with a random control cell of its plate. `DRY=1` prints the split and the group counts without writing.

`dump_train_zarr_cocktails.py` then reads the cocktail labels of the training zarr and writes the list of the 55 training
cocktails. The scorers read the training set from this list. A copy of the list is
`pipeline/morphogen/configs/train_cocktails_from_train_zarr.txt`.

```bash
python pipeline/morphogen/lib/build_morphogen_zarr_v3.py
python pipeline/morphogen/data_prep/dump_train_zarr_cocktails.py
```

- **Inputs:** raw counts, `morphogen_adata_meta.csv`, `morphogen_panel1980.npy` (step 4)
- **Outputs:** `$DEVO_PAPER_WORK/morphogen/datasets/morphogen_adata_panel1980_processed.h5ad`,
  `datasets/devo_pretraining_sets/morphogen_train_sets2_panel1980_v3.zarr` (99,200 rows),
  `datasets/devo_testsets/morphogen_test_sets2_panel1980_v3.zarr`,
  `$DEVO_PAPER_WORK/morphogen/morphogen/train_cocktails_from_train_zarr.txt`
- **Scripts:** [`pipeline/morphogen/lib/build_morphogen_zarr_v3.py`](../pipeline/morphogen/lib/build_morphogen_zarr_v3.py),
  [`pipeline/morphogen/lib/panel_a_design_matrix.py`](../pipeline/morphogen/lib/panel_a_design_matrix.py),
  [`pipeline/morphogen/data_prep/dump_train_zarr_cocktails.py`](../pipeline/morphogen/data_prep/dump_train_zarr_cocktails.py)
- **Resources:** list of the training cocktails: 35 s

## Notes

- The panel of step 1 (2,000 genes) and the panel of step 4 (1,980 genes) are two separate panels. The first one is used
  only for Figure S10A. All models and all scores use the second one.
- The main text counts the training set as the control, all single factors and 33 combinations.
  These are the 55 training cocktails of step 6.
<!-- nav -->
[Contents](README.md) | Previous: [Morphogen screen: data and software](4a_00_data_and_software.md) | Next: [Morphogen screen: held-out cocktails of the deployed split](4a_02_morphogen_heldout_combinations.md)
