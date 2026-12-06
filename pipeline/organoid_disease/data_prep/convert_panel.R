# Mouse cortex atlas (GEO GSE328363): raw counts of the 1,925 panel genes and the cell table, per stage.
# Step 1 of methods/3_06_asd_mouse_cortex_data.md.
#   Rscript pipeline/organoid_disease/data_prep/convert_panel.R        (after `source pipeline/env.sh`)
# Input   $DEVO_PAPER_DATA/organoid_disease/schwarz2026/GSE328363_<tag>_diet_seurat_RNA_assay.rds  (tag: cx_e14, cx_p4, cx_p14, cb_p4)
#         pipeline/organoid_disease/configs/panel_human_mouse.tsv   (human symbol, mouse ortholog; gene order of the model)
# Output  $DEVO_PAPER_WORK/organoid_disease/schwarz2026/panel/<tag>_panel_counts.mtx  (1,925 genes x cells; a gene absent from the file is 0)
#         $DEVO_PAPER_WORK/organoid_disease/schwarz2026/panel/<tag>_meta.csv
# Resources used: 1 CPU, about 5 minutes; Seurat with the SeuratObject of the rds files.
suppressMessages({library(Seurat); library(Matrix)})
raw <- file.path(Sys.getenv("DEVO_PAPER_DATA"), "organoid_disease", "schwarz2026")
out <- file.path(Sys.getenv("DEVO_PAPER_WORK"), "organoid_disease", "schwarz2026", "panel")
dir.create(out, recursive=TRUE, showWarnings=FALSE)
pm <- read.table(file.path(Sys.getenv("DEVO_PAPER_REPO"), "pipeline", "organoid_disease", "configs", "panel_human_mouse.tsv"),
                 sep="\t", header=FALSE, stringsAsFactors=FALSE, quote="", col.names=c("human","mouse"))
for (tag in c("cx_e14","cx_p4","cx_p14","cb_p4")) {
  o <- readRDS(file.path(raw, sprintf("GSE328363_%s_diet_seurat_RNA_assay.rds", tag)))
  m <- GetAssayData(o, layer="counts")
  tot <- Matrix::colSums(m); ng <- Matrix::colSums(m > 0)
  idx <- match(pm$mouse, rownames(m))
  sub <- m[idx[!is.na(idx)], , drop=FALSE]
  full <- Matrix(0, nrow=nrow(pm), ncol=ncol(m), sparse=TRUE)
  full[which(!is.na(idx)), ] <- sub
  writeMM(full, file.path(out, sprintf("%s_panel_counts.mtx", tag)))
  md <- o@meta.data; md$total_counts_all_genes <- tot; md$n_genes_all <- ng; md$barcode <- colnames(m)
  write.csv(md, file.path(out, sprintf("%s_meta.csv", tag)), row.names=FALSE)
  cat(tag, ": cells", ncol(m), " genes in file", nrow(m), " panel genes found", sum(!is.na(idx)), "of", nrow(pm), " integer counts", all(abs(sub@x - round(sub@x)) < 1e-6), "\n")
  rm(o, m, sub, full); gc()
}
cat("CONVERT_DONE\n")
