<!-- nav -->
[Contents](README.md) | Previous: [Embryo section: data, software and conventions](2_00_data_and_software.md) | Next: [Embryo atlases: optimal-transport trajectories](2_02_embryo_ot_trajectories.md)
# Embryo atlases: preprocessing and gene panel

**Results section:** Devo iterates and steers cell-state transitions across embryogenesis  
**Paragraph of the main text:** "We trained Devo on mouse, zebrafish, and human embryos ..."  
**Figures:** 2A (schematic), S1

The embryo model is trained on three atlases: mouse (E3.5 to E13.5), zebrafish (3.3 to 24 hours post fertilization) and human (Carnegie stages 12 to 16), 1,760,998 cells in total. This page brings the downloaded stage files (see [data and software](2_00_data_and_software.md)) to one shared gene panel of 1,925 genes and to one normalisation. Steps 1 and 2 convert and process the stage files. Steps 3 and 4 count the cells per species and stage, and step 5 draws Figure S1 from these counts. The processed stage files are the input of the optimal-transport step ([next page](2_02_embryo_ot_trajectories.md)) and of every scorer. Figure 2A is a schematic of the benchmark design that was drawn by hand.

## Step 1. Convert the Seurat stage files to h5ad

The R script [`01a.load_file.R`](../pipeline/embryo/data_prep/notebook/01a.load_file.R) converts every mouse and zebrafish stage file to an h5ad file with raw counts and the cell metadata of the atlas. The cell type labels are in `cell_type` or `cell_state`, and the stage is in `day`.

```bash
mkdir -p $DEVO_PAPER_WORK/embryo/notebook && cd $DEVO_PAPER_WORK/embryo/notebook
Rscript $DEVO_PAPER_REPO/pipeline/embryo/data_prep/notebook/01a.load_file.R    # reads and writes ../datasets/
```

- **Inputs:** `$DEVO_PAPER_DATA/embryo/mouse_data/seurat_object_<stage>.rds`, `$DEVO_PAPER_DATA/embryo/zebrafish_data/seurat_object_hpf<h>.rds`
- **Outputs:** `$DEVO_PAPER_WORK/embryo/datasets/{mouse_data,zebrafish_data}/seurat_object_<stage>.h5ad`
- **Scripts:** [`01a.load_file.R`](../pipeline/embryo/data_prep/notebook/01a.load_file.R)

## Step 2. Select the gene panel and process every stage

The notebook [`01b.find_used_genes.ipynb`](../pipeline/embryo/data_prep/notebook/01b.find_used_genes.ipynb) maps mouse and zebrafish Ensembl identifiers to symbols (mygene) and then to human ortholog symbols (`HOM_AllOrganism.rpt`). The panel is the set of human genes that are in the human atlas, in the organoid gene list `gene_list_organoid.npy` and among the orthologs of both other species, without mitochondrial and ribosomal protein genes. It has 1,925 genes in human symbols. Every stage is then renamed to human symbols, genes with the same symbol are summed, the matrix is restricted to the panel, normalised to 10,000 counts per cell and log1p transformed.

Mouse stage E8.5b is processed in the same way by two scripts of this repository, because the notebook does not include it. E8.5b is the first stage of the second mouse atlas and has the same age as E8.5a. It is a link of the optimal-transport chain, and it is excluded from training. [`convert_e85b.R`](../pipeline/embryo/data_prep/convert_e85b.R) exports counts, genes, barcodes and metadata of the Seurat object as plain files. [`process_e85b.py`](../pipeline/embryo/data_prep/process_e85b.py) applies the procedure of the notebook to `seurat_object_E8.5b.h5ad` (154,313 cells, 24,552 genes).

```bash
# run the notebook pipeline/embryo/data_prep/notebook/01b.find_used_genes.ipynb
# (working directory $DEVO_PAPER_WORK/embryo/notebook, PYTHONPATH=$DEVO_PKG), then for mouse E8.5b:
Rscript pipeline/embryo/data_prep/convert_e85b.R
python pipeline/embryo/data_prep/process_e85b.py    # reads DEVO_PKG
```

- **Inputs:** the h5ad files of step 1; `$DEVO_PAPER_DATA/embryo/human_data/GSE157329_*.gz`; `$DEVO_PAPER_DATA/embryo/HOM_AllOrganism.rpt`; `$DEVO_PAPER_WORK/embryo/datasets/gene_list_organoid.npy`; for E8.5b `$DEVO_PAPER_DATA/embryo/mouse_data/seurat_object_E8.5b.rds`
- **Outputs:** `$DEVO_PAPER_WORK/embryo/datasets/filtered_genes.npy` (the panel, also stored as `source_data/embryo/gene_panel_1925.txt`); `seurat_object_<stage>_processed.h5ad` per mouse and zebrafish stage; `human_data/human_embryo_processed.h5ad`; `$DEVO_PAPER_WORK/embryo/e85b/e85b_*.{mtx,csv}` and `$DEVO_PAPER_WORK/embryo/e85b/seurat_object_E8.5b_processed.h5ad`
- **Scripts:** [`01b.find_used_genes.ipynb`](../pipeline/embryo/data_prep/notebook/01b.find_used_genes.ipynb), [`pipeline/embryo/data_prep/convert_e85b.R`](../pipeline/embryo/data_prep/convert_e85b.R), [`pipeline/embryo/data_prep/process_e85b.py`](../pipeline/embryo/data_prep/process_e85b.py)

## Step 3. Write the cell metadata tables

The notebooks `01c-1.prep_train_data_{mouse,zebrafish,human}.ipynb` in [`pipeline/embryo/data_prep/notebook/`](../pipeline/embryo/data_prep/notebook/) concatenate the processed stage files of a species and write one metadata row per cell. Only the cells of these notebooks that write `<species>_meta.csv` are needed. The other cells build training sets of random pairs, which no model of the paper uses.

```bash
# run the cells that write <species>_meta.csv in
# pipeline/embryo/data_prep/notebook/01c-1.prep_train_data_{mouse,zebrafish,human}.ipynb
# (working directory $DEVO_PAPER_WORK/embryo/notebook, PYTHONPATH=$DEVO_PKG)
```

- **Inputs:** the processed stage files of step 2
- **Outputs:** `$DEVO_PAPER_WORK/embryo/datasets/{mouse,zebrafish,human}_meta.csv`
- **Scripts:** the three notebooks of the Devo package

## Step 4. Count the cells per species and stage

[`count_atlas_cells.py`](../pipeline/embryo/data_prep/count_atlas_cells.py) counts the rows of the three metadata tables per stage and shortens the mouse stage labels ("embryonic day 7.25" becomes "E7.25"). The table has 37 rows: 1,504,655 mouse, 185,140 human and 71,203 zebrafish cells. Mouse E8.5b is not in the mouse metadata table and is not counted. With `--inplace` the table is written to `source_data/embryo/`; without it, to `$DEVO_PAPER_WORK/embryo/`.

```bash
python pipeline/embryo/data_prep/count_atlas_cells.py --inplace
```

- **Inputs:** `$DEVO_PAPER_WORK/embryo/datasets/{mouse,zebrafish,human}_meta.csv`
- **Outputs:** `source_data/embryo/atlas_cell_counts.csv` (`species`, `stage`, `n_cells`)
- **Scripts:** [`pipeline/embryo/data_prep/count_atlas_cells.py`](../pipeline/embryo/data_prep/count_atlas_cells.py)
- **Resources:** CPU, less than 1 min, 2 GB

## Step 5. Draw Figure S1

The inner disc shows the cells per species and the outer ring shows the cells per stage within each species, shaded from dark to light. The stage labels, the percentages, the title and the key of the figure were added by hand.

![Figure S1](img/FigureS1/figS1_atlas_donut.png)

```bash
python code/embryo/plot_figS1_atlas_donut.py
```

- **Inputs:** `source_data/embryo/atlas_cell_counts.csv`
- **Outputs:** `panels/FigureS1/figS1_atlas_donut.pdf`
- **Scripts:** [`code/embryo/plot_figS1_atlas_donut.py`](../code/embryo/plot_figS1_atlas_donut.py)

## Notes

- Steps 1 to 3 run notebooks and a script of the Devo package, which is not part of this repository. Step 2 needs network access for the mygene query.
- No script of this repository writes the organoid gene list `gene_list_organoid.npy` that step 2 reads.
- No script of this repository assembles `seurat_object_E8.5b.h5ad` from the four files that `convert_e85b.R` exports. The file must hold the count matrix transposed to cells x genes, the Ensembl identifiers as variable names and the metadata table as `obs`.
- The plotting script of Figure S1 draws no wedge for the mouse stages E7.0 and E8.0 in the outer ring, and it draws the human wedges in the order CS13-14, CS15-16, CS12 (see the header of the script).
<!-- nav -->
[Contents](README.md) | Previous: [Embryo section: data, software and conventions](2_00_data_and_software.md) | Next: [Embryo atlases: optimal-transport trajectories](2_02_embryo_ot_trajectories.md)
