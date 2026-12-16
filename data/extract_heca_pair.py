"""Extract the HECA subset used in the benchmark, reading only the needed rows (low memory).

Controls only (Endometrial_pathology == 'C'), menstrual phase from 'Binary Stage'
(Proliferative / Secretory), donor = 'genotype'. Phase-agnostic types:
  Stromal    = eStromal, eStromal_cycling, eStromal_MMPs, dStromal_early/mid/late
  Epithelial = lineage Epithelial excluding Ciliated / preCiliated
Donors need >= MIN_CELLS of both types; up to MAX_PER cells sampled per donor x type.
Genes restricted to the Xenium Prime 5K panel; raw counts from layers/counts.
Usage: python extract_heca_pair.py <heca.h5ad> <panel.csv> <out.h5ad> [max_per] [min_cells] [Epithelial|Immune]
"""
import sys, h5py, numpy as np, pandas as pd, anndata as ad, scipy.sparse as sp
from anndata.io import read_elem

src, panel_csv, out = sys.argv[1:4]
MAX_PER = int(sys.argv[4]) if len(sys.argv) > 4 else 60
MIN_CELLS = int(sys.argv[5]) if len(sys.argv) > 5 else 30
SECOND = sys.argv[6] if len(sys.argv) > 6 else 'Epithelial'   # 'Epithelial' or 'Immune'
f = h5py.File(src, 'r')
obs = read_elem(f['obs'])
genes = read_elem(f['var/_index']) if 'var/_index' in f else None
genes = np.asarray(f['var/_index'][:]).astype(str)

strom = ['eStromal', 'eStromal_cycling', 'eStromal_MMPs', 'dStromal_early', 'dStromal_mid', 'dStromal_late']
ptype = pd.Series(None, index=obs.index, dtype=object)
ptype[obs.celltype.isin(strom).values] = 'Stromal'
if SECOND == 'Epithelial':
    ptype[((obs.lineage == 'Epithelial') & ~obs.celltype.isin(['Ciliated', 'preCiliated'])).values] = 'Epithelial'
elif SECOND == 'Immune':
    ptype[(obs.lineage == 'Immune').values] = 'Immune'
else:
    raise SystemExit('unknown second type')
keep = ((obs.Endometrial_pathology == 'C') & obs['Binary Stage'].isin(['Proliferative', 'Secretory'])
        & ptype.notna()).values
o = pd.DataFrame({'cell_type': ptype.values, 'phase': obs['Binary Stage'].astype(str).values,
                  'donor': obs.genotype.astype(str).values, 'dataset': obs.dataset.astype(str).values,
                  'stage': obs.Stage.astype(str).values, 'celltype_orig': obs.celltype.astype(str).values},
                 index=obs.index.astype(str))
o['row'] = np.arange(len(o))
o = o[keep]
cnt = pd.crosstab(o.donor, o.cell_type)
good = cnt.index[(cnt.min(axis=1) >= MIN_CELLS)]
o = o[o.donor.isin(good)]
rng = np.random.default_rng(0)
rows = []
for _, g in o.groupby(['donor', 'cell_type']):
    rows.extend(rng.choice(g.row.values, min(len(g), MAX_PER), replace=False))
rows = np.sort(np.array(rows))

panel = pd.read_csv(panel_csv).gene_name.astype(str)
gmask = np.isin(genes, panel.values)
gidx = np.where(gmask)[0]
print(f'panel genes in HECA: {gmask.sum()} / {len(panel)}', flush=True)

grp = f['layers/counts']
indptr = grp['indptr'][:]
mats = []
for r in rows:
    s, e = indptr[r], indptr[r + 1]
    idx = grp['indices'][s:e]; dat = grp['data'][s:e]
    v = np.zeros(len(genes), dtype=np.float32); v[idx] = dat
    mats.append(sp.csr_matrix(v[gidx]))
X = sp.vstack(mats).tocsr()
print('integer counts:', np.allclose(X.data, np.round(X.data)), 'max', X.max(), flush=True)
oo = obs.iloc[rows][[]].copy()
sub = o.set_index('row').loc[rows].drop(columns=[])
sub.index = obs.index[rows].astype(str)
A = ad.AnnData(X=X, obs=sub, var=pd.DataFrame(index=genes[gidx]))
A.write_h5ad(out, compression='gzip')
print(A)
print(pd.crosstab([A.obs.phase, A.obs.donor], A.obs.cell_type).to_string())
print(pd.crosstab(A.obs.phase, A.obs.dataset).to_string())
