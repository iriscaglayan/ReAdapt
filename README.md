# ReAdapt: regularized reference adaptation for decontamination under menstrual-phase mismatch

Reference-based decontamination of imaging-based spatial transcriptomics (RCTD + SPLIT) assumes that the single-cell reference matches the biological state of the sample. ReAdapt adapts the reference to the sample through per-cell-type, per-gene shifts δ with a Gaussian prior δ ~ N(0, τ²), fitted by an expectation–maximization-type algorithm. In each round, the E-step splits each confident cell's counts between its own type and its neighbour's. The repository also holds the semi-synthetic benchmark built from the Human Endometrial Cell Atlas (HECA), restricted to the Xenium Prime 5K panel.

## Repository layout

```
readapt-repo/
├── radapt.py              the method (installable: pip install .)
├── run_benchmark.py       main benchmark: spillover, RCTD + SPLIT, every method, scoring
├── run_decontx.py         DecontX baseline on the identical benchmark targets
├── bench_utils.py         donor splits, phase genes, contaminant markers, metrics
├── donor_metrics.py       per donor x cell type phase-gap attenuation and count error
├── R/
│   ├── rctd_split.R       RCTD (doublet mode) + SPLIT purification, called by run_benchmark.py
│   └── decontx_run.R      DecontX, called by run_decontx.py
├── data/
│   └── extract_heca_pair.py   builds the benchmark subsets from HECA
└── analysis/
    ├── em_rounds_check.py      EM convergence over 12 rounds (Supplementary Fig. S2)
    ├── known_delta_sim.py      simulation with planted shifts (Methods 2.8, Results 3.6)
    ├── immune_pair_summary.py  second cell-type pair (Supplementary Table S2)
    ├── significance_tests.py   donor- and unit-level paired tests, Holm-corrected (Supplementary Table S4)
    ├── summarize_results.py    prints mean metrics for one results.csv
    └── make_figures.py         Figures 1-5, Supplementary Figures S1-S4, Supplementary Table S1
```

Method names in the result files map to the paper as follows:

| In code | In the paper |
|---|---|
| `reg_mix` | ReAdapt |
| `split` | SPLIT |
| `reg` | Naive (no E-step split) |
| `free_mix` | Unpenalized (τ² = ∞) |
| `shared` | Shared shift (τ² = 0) |
| `uncorrected` | No correction |
| reference `matched` / `mismatched` / `pooled` | same-phase / opposite-phase / pooled reference |

## Using ReAdapt on your own data

```python
from radapt import run_method
# Y: cells x genes observed counts; ptype, qtype: primary and secondary cell type of each cell (e.g. from RCTD doublet mode);
# R: K x G reference profiles (rows sum to 1); a0: initial own-type weights (e.g. RCTD w_first / (w_first + w_second))
cleaned, weights, adapted_profiles = run_method(Y, ptype, qtype, type_names, R, "reg_mix", tau2=0.05, a0=a0)
```

Fit one group of cells that share a biological state (for example one tissue section) at a time.

## Requirements

Tested with Python 3.13 (numpy 2.5, pandas 3.0, scipy 1.18, anndata 0.13, h5py 3.16, matplotlib 3.11, pillow 13) and R 4.4.3 (spacexr 2.2.1, SPLIT 0.3.0, celda 1.22.0, Matrix 1.7.6).

```bash
pip install -r requirements.txt
pip install .        # optional: installs the method itself (import radapt)
# R: install spacexr, SPLIT and celda (Bioconductor) as described in their own documentation
export RSCRIPT=$(which Rscript)   # optional; run_benchmark.py finds Rscript on the PATH otherwise
```

## Data

Download the HECA object with raw counts (`endometriumAtlasV2_cells_with_counts.h5ad`, Marečková et al., 2024) and the Xenium Prime 5K Human Pan Tissue & Pathways panel gene list from 10x Genomics. Then extract the two benchmark subsets:

```bash
python data/extract_heca_pair.py endometriumAtlasV2_cells_with_counts.h5ad <panel.csv> heca_subset.h5ad 60 30 Epithelial
python data/extract_heca_pair.py endometriumAtlasV2_cells_with_counts.h5ad <panel.csv> heca_subset_immune.h5ad 60 30 Immune
```

The extraction keeps control donors only, assigns proliferative or secretory phase, keeps donors with at least 30 cells of each type, and samples up to 60 cells per donor and type. It reads only the rows it needs, so it runs on a laptop.

## Reproducing the paper

Run every command from the repository root. A full benchmark run takes several hours on 2 cores, RCTD taking the longest to run.

```bash
T="--phases Proliferative,Secretory --seeds 3"

# Pair 1, stromal + epithelial
python run_benchmark.py heca_subset.h5ad out_heca --types Stromal,Epithelial $T          # same- and opposite-phase reference, all 6 conditions
python run_benchmark.py heca_subset.h5ad out_pooled --types Stromal,Epithelial $T --conditions orig_0,orig_10 --refmodes matched,mismatched,pooled
python run_benchmark.py heca_subset.h5ad out_pooled_thin --types Stromal,Epithelial $T --conditions thin_5,thin_10,thin_15,thin_20 --refmodes pooled
python run_decontx.py heca_subset.h5ad out_decontx --types Stromal,Epithelial $T
python run_decontx.py heca_subset.h5ad out_decontx_labels --types Stromal,Epithelial $T --with_labels

# Pair 2, stromal + immune
python run_benchmark.py heca_subset_immune.h5ad out_immune --types Stromal,Immune $T --conditions orig_10,thin_10 --refmodes matched,mismatched,pooled
python run_benchmark.py heca_subset_immune.h5ad out_immune_orig0 --types Stromal,Immune $T --conditions orig_0 --refmodes matched,mismatched,pooled
python run_decontx.py heca_subset_immune.h5ad out_immune_decontx --types Stromal,Immune $T
python run_decontx.py heca_subset_immune.h5ad out_immune_decontx_labels --types Stromal,Immune $T --with_labels

# Analyses, tables and figures (written to results/)
python analysis/em_rounds_check.py
python analysis/immune_pair_summary.py
python analysis/known_delta_sim.py
python analysis/significance_tests.py
python analysis/make_figures.py
```

Each benchmark folder holds `results.csv`, one row per seed, condition, reference and method, with these columns:

- `lfc_err`: phase error
- `resid`: residual spillover
- `mae`: mean absolute error of log-normalized expression against the spillover-free counts
- `tau2`: the penalty chosen on validation donors

`donor_metrics.csv` holds, per donor × cell type, the phase-gap attenuation and the count error reported in the paper (`count_err_vs_clean`: summed absolute count difference over genes divided by the spillover-free library size). `python analysis/summarize_results.py out_pooled/results.csv` prints the summary tables.

**Conditions:** `orig_X` adds X% mean spillover to the original counts. `thin_X` first thins the counts to 30% mean detection, then adds X% spillover. Donors are split into reference (about 40%), validation (about 20%) and test (about 40%) sets within each phase, with three random splits.


