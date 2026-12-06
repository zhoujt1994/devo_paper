# Mouse cortex atlas (GEO GSE328363): pseudobulk raw counts over all genes, per animal (`sample`) and cell class, and
# per animal over all cells ("ALL"), for DESeq2. Step 2 of methods/3_06_asd_mouse_cortex_data.md.
#   Rscript pipeline/organoid_disease/data_prep/pseudobulk_all.R        (after `source pipeline/env.sh`)
# Input   $DEVO_PAPER_DATA/organoid_disease/schwarz2026/GSE328363_<tag>_diet_seurat_RNA_assay.rds  (tag: cx_e14, cx_p4, cx_p14)
# Output  $DEVO_PAPER_WORK/organoid_disease/schwarz2026/pseudobulk/<tag>_<level>_counts.csv  (genes x groups)
#         $DEVO_PAPER_WORK/organoid_disease/schwarz2026/pseudobulk/<tag>_<level>_groups.csv  (level: final_annotation_class, ALL)
# Resources used: 1 CPU, about 2 minutes.
suppressMessages({library(Seurat); library(Matrix)})
raw <- file.path(Sys.getenv("DEVO_PAPER_DATA"), "organoid_disease", "schwarz2026")
out <- file.path(Sys.getenv("DEVO_PAPER_WORK"), "organoid_disease", "schwarz2026", "pseudobulk")
dir.create(out, recursive=TRUE, showWarnings=FALSE)
for (tag in c("cx_e14","cx_p4","cx_p14")) {
  o <- readRDS(file.path(raw, sprintf("GSE328363_%s_diet_seurat_RNA_assay.rds", tag)))
  m <- GetAssayData(o, layer="counts"); md <- o@meta.data
  for (lev in c("final_annotation_class", "ALL")) {
    cls <- if (lev == "ALL") rep("ALL", nrow(md)) else as.character(md[[lev]])
    g <- factor(paste(md$sample, cls, sep="|"))
    D <- sparse.model.matrix(~ 0 + g); colnames(D) <- levels(g)
    pb <- as.matrix(m %*% D)
    n <- as.integer(table(g))
    write.csv(pb, file.path(out, sprintf("%s_%s_counts.csv", tag, lev)))
    info <- unique(data.frame(group=as.character(g), sample=md$sample, cls=cls, genotype=md$genotype, sex=md$sex,
                              mgroup=md$InternalMultiplex_Group, stringsAsFactors=FALSE))
    info$n_cells <- n[match(info$group, levels(g))]
    write.csv(info, file.path(out, sprintf("%s_%s_groups.csv", tag, lev)), row.names=FALSE)
    cat(tag, lev, ": genes", nrow(pb), " groups", ncol(pb), "\n")
  }
  rm(o, m); gc()
}
cat("PB_DONE\n")
