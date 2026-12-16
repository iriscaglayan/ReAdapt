# Reference-free decontamination with DecontX (celda) on one target set.
# Usage: Rscript R/decontx_run.R <workdir>
# workdir contains tgt.mtx (genes x cells); writes decontx.mtx (genes x cells) and decontx_contam.csv
suppressPackageStartupMessages({library(Matrix); library(celda)})
wd <- commandArgs(trailingOnly = TRUE)[1]
m <- as(readMM(file.path(wd, "tgt.mtx")), "CsparseMatrix")
m <- round(m)
rownames(m) <- paste0("g", seq_len(nrow(m))); colnames(m) <- paste0("c", seq_len(ncol(m)))
zf <- file.path(wd, "z.txt")
z <- if (file.exists(zf)) readLines(zf) else NULL   # optional cell labels; NULL = clusters learned from the data
res <- decontX(x = m, z = z, seed = 12345, verbose = FALSE)
writeMM(as(res$decontXcounts, "CsparseMatrix"), file.path(wd, "decontx.mtx"))
write.csv(data.frame(cell = colnames(m), contamination = res$contamination, cluster = res$z),
          file.path(wd, "decontx_contam.csv"), row.names = FALSE)
cat("done", ncol(m), "cells, clusters:", length(unique(res$z)), "\n")
