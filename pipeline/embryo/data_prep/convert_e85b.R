# Export the mouse E8.5b Seurat object to plain files (step 2 of methods/2_01_embryo_atlases_and_gene_panel.md).
#
# E8.5b is the first stage of the second mouse atlas (same age as E8.5a, different protocol). It is part of the OT chain but it is
# not in the processed stage files that the package notebooks write, so it is converted here.
#
# Input   $DEVO_PAPER_DATA/embryo/mouse_data/seurat_object_E8.5b.rds
# Output  $DEVO_PAPER_WORK/embryo/e85b/e85b_counts.mtx      raw counts, genes x cells (MatrixMarket)
#         $DEVO_PAPER_WORK/embryo/e85b/e85b_genes.csv       gene identifiers (Ensembl)
#         $DEVO_PAPER_WORK/embryo/e85b/e85b_metadata.csv    cell metadata (day, cell_state, cell_type, ...)
#         $DEVO_PAPER_WORK/embryo/e85b/e85b_barcodes.csv    cell barcodes
# Run     Rscript pipeline/embryo/data_prep/convert_e85b.R        (after `source pipeline/env.sh`)
library(Seurat)
library(Matrix)

data_dir <- file.path(Sys.getenv("DEVO_PAPER_DATA"), "embryo", "mouse_data")
out_dir <- file.path(Sys.getenv("DEVO_PAPER_WORK"), "embryo", "e85b")
dir.create(out_dir, recursive = TRUE, showWarnings = FALSE)

cat("Loading E8.5b RDS...\n")
obj <- readRDS(file.path(data_dir, "seurat_object_E8.5b.rds"))

cat("Object dimensions:", dim(obj), "\n")
cat("Assays:", names(obj@assays), "\n")
cat("Metadata columns:", paste(colnames(obj@meta.data), collapse=", "), "\n")

# Extract count matrix (genes x cells -> transpose for h5ad convention)
counts <- GetAssayData(obj, slot = "counts")
cat("Count matrix:", dim(counts), "\n")

# Save as MatrixMarket + metadata for Python to read
cat("Writing count matrix...\n")
writeMM(counts, file.path(out_dir, "e85b_counts.mtx"))

# Gene names
write.csv(data.frame(gene=rownames(counts)), file.path(out_dir, "e85b_genes.csv"), row.names=FALSE)

# Cell metadata
write.csv(obj@meta.data, file.path(out_dir, "e85b_metadata.csv"))

# Cell barcodes
write.csv(data.frame(barcode=colnames(counts)), file.path(out_dir, "e85b_barcodes.csv"), row.names=FALSE)

cat("Done. Files: e85b_counts.mtx, e85b_genes.csv, e85b_metadata.csv, e85b_barcodes.csv\n")

# Print some metadata info
cat("\nCell type distribution:\n")
if ("cell_type" %in% colnames(obj@meta.data)) {
    print(table(obj@meta.data$cell_type))
} else if ("cell_state" %in% colnames(obj@meta.data)) {
    print(table(obj@meta.data$cell_state))
}
cat("\nMetadata head:\n")
print(head(obj@meta.data))
