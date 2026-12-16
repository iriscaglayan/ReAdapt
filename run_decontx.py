"""Reference-free baseline: DecontX on the same benchmark targets as run_benchmark.py.

Rebuilds the identical donor splits, thinning and spillover (same RNG calls, same order),
runs DecontX on the validation+test target cells of each phase (as RCTD/SPLIT were),
and scores test donors with the same metrics. DecontX uses no scRNA-seq reference,
so there is one result per seed x condition (ref = 'none').

Usage: python run_decontx.py heca_subset.h5ad out_decontx --types Stromal,Epithelial --phases Proliferative,Secretory
"""
import argparse, os, subprocess
import numpy as np, pandas as pd, anndata as ad, scipy.sparse as sp, scipy.io as sio
from donor_metrics import phase_genes_by_type, donor_attenuation
from bench_utils import split_donors, phase_genes, contaminant_markers, evaluate, reference_profiles
from run_benchmark import contaminate, CONDITIONS, RSCRIPT, HERE


def run_decontx(wd, Ytgt, z=None):
    os.makedirs(wd, exist_ok=True)
    if not os.path.exists(f'{wd}/decontx.mtx'):
        sio.mmwrite(f'{wd}/tgt.mtx', sp.csr_matrix(Ytgt.T))
        if z is not None:
            open(f'{wd}/z.txt', 'w').write('\n'.join(z))
        r = subprocess.run([RSCRIPT, f'{HERE}/R/decontx_run.R', wd], capture_output=True, text=True)
        open(f'{wd}/R.log', 'w').write(r.stdout + r.stderr)
        if r.returncode != 0:
            raise RuntimeError(f'DecontX failed in {wd}:\n' + r.stderr[-2000:])
    D = sio.mmread(f'{wd}/decontx.mtx').tocsr().T.toarray()
    c = pd.read_csv(f'{wd}/decontx_contam.csv')
    return D, c


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('h5ad'); ap.add_argument('outdir')
    ap.add_argument('--types', required=True); ap.add_argument('--phases', required=True)
    ap.add_argument('--seeds', type=int, default=3)
    ap.add_argument('--det_mean', type=float, default=0.3)
    ap.add_argument('--with_labels', action='store_true', help='give DecontX the true cell-type labels (its best case)')
    args = ap.parse_args()
    os.makedirs(args.outdir, exist_ok=True)
    types, phases = args.types.split(','), args.phases.split(',')

    A = ad.read_h5ad(args.h5ad)
    X = A.layers['counts'] if 'counts' in A.layers else A.X
    X = X.toarray() if sp.issparse(X) else np.asarray(X)
    obs = A.obs[['cell_type', 'phase', 'donor']].astype(str).reset_index(drop=True)
    keep = obs.cell_type.isin(types).values & obs.phase.isin(phases).values
    X, obs = X[keep], obs[keep].reset_index(drop=True)
    keepg = (X > 0).sum(0) >= 10
    X = X[:, keepg]
    print(f'cells={X.shape[0]} genes={X.shape[1]}', flush=True)

    rows, donor_rows = [], []
    mname = 'decontx_labels' if args.with_labels else 'decontx'
    for seed in range(args.seeds):
        # --- identical to run_benchmark.main: same RNG calls in the same order ---
        rng = np.random.default_rng(seed)
        donors = split_donors(obs, phases, rng)
        ref_m = obs.donor.isin(sum([donors[p]['ref'] for p in phases], [])).values
        pgenes = phase_genes(X[ref_m], obs[ref_m], types, phases)
        pg_type = phase_genes_by_type(X[ref_m], obs[ref_m].reset_index(drop=True), types, phases)
        Rpb = {ph: reference_profiles(X[ref_m & (obs.phase == ph).values],
                                      obs.cell_type.values[ref_m & (obs.phase == ph).values], types)
               for ph in phases}
        markers = contaminant_markers(Rpb[phases[0]] + Rpb[phases[1]], types)
        det_p = rng.beta(args.det_mean * 5, (1 - args.det_mean) * 5, size=X.shape[1])
        tgt = ~ref_m
        Xthin = np.zeros_like(X, dtype=float)
        Xthin[tgt] = rng.binomial(X[tgt].astype(np.int64), det_p[None, :])
        obs_t = obs[tgt].reset_index(drop=True)
        for cond, thinned, cmean in CONDITIONS:
            Xc = np.zeros_like(X, dtype=float); Y = np.zeros_like(X, dtype=float)
            Xc[tgt] = Xthin[tgt] if thinned else X[tgt]
            Y[tgt], _ = contaminate(Xc[tgt], obs_t, types, cmean, seed)
            Yt = Y.copy()
            for ph in phases:
                tm = tgt & (obs.phase == ph).values
                wd = os.path.join(args.outdir, 'runs', f's{seed}_{cond}_{ph}')
                D, cinfo = run_decontx(wd, Y[tm], obs.cell_type.values[tm] if args.with_labels else None)
                Yt[tm] = D
                print(f'  DecontX seed={seed} {cond} {ph}: clusters={cinfo.cluster.nunique()}, '
                      f'mean contamination={cinfo.contamination.mean():.3f}', flush=True)
            m = obs.donor.isin(sum([donors[p]['test'] for p in phases], [])).values
            mae, lfc, resid = evaluate(Xc[m], Yt[m], obs[m].reset_index(drop=True), types, phases, pgenes, markers)
            rows.append(dict(seed=seed, cond=cond, thinned=thinned, cmean=cmean, ref='none', method=mname,
                             mae=mae, lfc_err=lfc, resid=resid))
            u = evaluate(Xc[m], Y[m], obs[m].reset_index(drop=True), types, phases, pgenes, markers)
            rows.append(dict(seed=seed, cond=cond, thinned=thinned, cmean=cmean, ref='none',
                             method='uncorrected_check', mae=u[0], lfc_err=u[1], resid=u[2]))  # must match run_benchmark
            dm = donor_attenuation(Xc[m], Y[m], Yt[m], obs[m].reset_index(drop=True), types, phases, pg_type, markers)
            donor_rows.append(dm.assign(seed=seed, cond=cond, thinned=thinned, cmean=cmean, ref='none', method=mname))
            pd.DataFrame(rows).to_csv(os.path.join(args.outdir, 'results.csv'), index=False)
            pd.concat(donor_rows).to_csv(os.path.join(args.outdir, 'donor_metrics.csv'), index=False)
            print(f'seed={seed} {cond}: phase_err={lfc:.4f} resid={resid:.4f}', flush=True)
    print('done', flush=True)


if __name__ == '__main__':
    main()
