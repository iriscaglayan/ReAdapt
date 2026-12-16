"""Prints mean phase error and residual spillover per condition, reference and method for one results.csv.
Usage: python analysis/summarize_results.py out_pooled/results.csv"""
import pandas as pd, sys
r = pd.read_csv(sys.argv[1]); r = r[r.method != 'val_scores']
t = r.groupby(['cond', 'ref', 'method'])[['lfc_err', 'resid', 'mae']].mean().round(4)
for c in ['lfc_err', 'resid']:
    print(f'\n== {c} (mean over seeds) ==')
    print(t[c].unstack('ref').reindex(columns=['matched', 'pooled', 'mismatched']).to_string())
print('\nseeds per cell:', r.groupby(['cond', 'ref', 'method']).size().unique())
