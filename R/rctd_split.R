# Run RCTD (doublet mode) on target cells with a given scRNA reference, then SPLIT purify().
# Usage: Rscript R/rctd_split.R <workdir>
# workdir contains: ref.mtx (genes x cells), ref_types.txt, ref_genes.txt,
#                   tgt.mtx (genes x cells), tgt_cells.txt
# writes: rctd_weights.csv (cell, first_type, second_type, w_first, w_second, spot_class),
#         split_purified.mtx (genes x cells)
suppressPackageStartupMessages({library(Matrix); library(spacexr); library(SPLIT)})
args <- commandArgs(trailingOnly = TRUE); wd <- args[1]
ncores <- if (length(args) > 1) as.integer(args[2]) else 2L
genes <- readLines(file.path(wd, "ref_genes.txt"))
ref <- as(readMM(file.path(wd, "ref.mtx")), "CsparseMatrix")
rtypes <- readLines(file.path(wd, "ref_types.txt"))
colnames(ref) <- paste0("r", seq_len(ncol(ref))); rownames(ref) <- genes
tgt <- as(readMM(file.path(wd, "tgt.mtx")), "CsparseMatrix")
tcells <- readLines(file.path(wd, "tgt_cells.txt"))
colnames(tgt) <- tcells; rownames(tgt) <- genes
ref <- round(ref); tgt_int <- round(tgt)

reference <- Reference(ref, factor(setNames(rtypes, colnames(ref))),
                       nUMI = setNames(colSums(ref), colnames(ref)), min_UMI = 10)
coords <- data.frame(x = seq_along(tcells), y = 0, row.names = tcells)
puck <- SpatialRNA(coords, tgt_int, nUMI = setNames(colSums(tgt_int), tcells))
rctd <- create.RCTD(puck, reference, max_cores = ncores, UMI_min = 10, counts_MIN = 5,
                    gene_cutoff = 0, fc_cutoff = 0.1, gene_cutoff_reg = 0, fc_cutoff_reg = 0.1,
                    CELL_MIN_INSTANCE = 10)
rctd <- run.RCTD(rctd, doublet_mode = "doublet")
rctd <- SPLIT::run_post_process_RCTD(rctd)
res <- rctd@results$results_df
w <- rctd@results$weights_doublet
out <- data.frame(cell = rownames(res), first_type = res$first_type, second_type = res$second_type,
                  w_first = w[rownames(res), 1], w_second = w[rownames(res), 2],
                  spot_class = res$spot_class)
write.csv(out, file.path(wd, "rctd_weights.csv"), row.names = FALSE)

inp <- convert_rctd_result_to_purify_input(rctd)
pur <- purify(counts = tgt, primary_cell_type = inp$primary_cell_type,
              deconvolution_weights = inp$deconvolution_weights,
              reference = Matrix::t(inp$reference))
pc <- if (is.list(pur) && !is.null(pur$purified_counts)) pur$purified_counts else pur
if (is.list(pc) && !inherits(pc, "Matrix")) pc <- pc[[1]]
pc <- pc[genes[genes %in% rownames(pc)], ]
writeMM(as(pc, "CsparseMatrix"), file.path(wd, "split_purified.mtx"))
writeLines(colnames(pc), file.path(wd, "split_cells.txt"))
writeLines(rownames(pc), file.path(wd, "split_genes.txt"))
# also save SPLIT's reference (cell types x genes) to check python purify equivalence
refm <- as.matrix(inp$reference)
write.csv(refm, file.path(wd, "split_reference.csv"))
dw <- as.matrix(inp$deconvolution_weights)
write.csv(dw, file.path(wd, "split_dweights.csv"))
writeLines(capture.output(str(pur, max.level = 1)), file.path(wd, "purify_str.txt"))
cat("ok\n")
