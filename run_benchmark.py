"""Benchmark with real RCTD (doublet mode) + real SPLIT v0.3.0 as stage 0 / baseline.

For each seed x contamination level x reference mode (matched/mismatched) x target phase:
  1. RCTD doublet mode on validation+test target cells, reference = reference donors of ref phase
  2. SPLIT purify() with RCTD weights            -> method 'split'
  3. Adaptation methods use RCTD first/second type and weight as stage 0,
     SPLIT's reference (RCTD cell_type_info) as r_kg.
tau2 selected on validation donors by phase-LFC error; all metrics reported on test donors.

Usage: python run_benchmark.py <input.h5ad> <outdir> --types A,B --phases P,S [--seeds 3]
"""
import argparse, json, os, shutil, subprocess, time
import numpy as np, pandas as pd, anndata as ad, scipy.sparse as sp, scipy.io as sio
from radapt import run_method
from donor_metrics import phase_genes_by_type, donor_attenuation
from bench_utils import (split_donors, phase_genes, contaminant_markers,
                       evaluate, reference_profiles)

RSCRIPT = os.environ.get('RSCRIPT', shutil.which('Rscript') or 'Rscript')
HERE = os.path.dirname(os.path.abspath(__file__))
METHODS = ['uncorrected', 'split', 'shared', 'free', 'reg', 'free_mix', 'reg_mix']
TAU_GRID = [0.01, 0.05, 0.2, 1.0]


CONDITIONS = [  # (name, thinned, mean added contamination)
    ('orig_0', False, 0.0), ('orig_10', False, 0.10),
    ('thin_5', True, 0.05), ('thin_10', True, 0.10), ('thin_15', True, 0.15), ('thin_20', True, 0.20)]


def contaminate(Xclean, obs, types, cmean, seed, conc=10.0):
    """Add spillover from the other type (same donor+phase pseudobulk of Xclean).
    Per-cell target fractions and Poisson draws use a RNG keyed only by (seed, cmean), so the
    unthinned and thinned runs at the same level get the same contaminating type and the same
    per-cell target fraction (fraction of final observed counts)."""
    Y = Xclean.astype(float).copy(); c = np.zeros(len(obs))
    if cmean == 0:
        return Y, c
    rng = np.random.default_rng([seed, int(round(cmean * 1000)), 7])
    target = np.clip(rng.beta(cmean * conc, (1 - cmean) * conc, size=len(obs)), 0, 0.9)
    U = rng.random(Xclean.shape)                       # common uniforms -> paired Poisson draws
    from scipy.stats import poisson
    for (d, ph), idx in obs.groupby(['donor', 'phase']).indices.items():
        for i, p in enumerate(types):
            cells = idx[obs.cell_type.values[idx] == p]
            src = idx[obs.cell_type.values[idx] == types[1 - i]]
            if len(cells) == 0:
                continue
            prof = Xclean[src].sum(0) if len(src) else Xclean[obs.cell_type.values == types[1 - i]].sum(0)
            prof = prof / prof.sum()
            nadd = target[cells] / (1 - target[cells]) * Xclean[cells].sum(1)
            lam = nadd[:, None] * prof[None, :]
            Y[cells] += poisson.ppf(U[cells], lam)
            c[cells] = 1 - Xclean[cells].sum(1) / np.maximum(Y[cells].sum(1), 1)
    return Y, c


def run_rctd_split(wd, Xref, ref_types, Ytgt, genes, ncores):
    os.makedirs(wd, exist_ok=True)
    if not os.path.exists(f'{wd}/split_purified.mtx'):
        sio.mmwrite(f'{wd}/ref.mtx', sp.csr_matrix(Xref.T))
        open(f'{wd}/ref_types.txt', 'w').write('\n'.join(ref_types))
        open(f'{wd}/ref_genes.txt', 'w').write('\n'.join(genes))
        sio.mmwrite(f'{wd}/tgt.mtx', sp.csr_matrix(Ytgt.T))
        open(f'{wd}/tgt_cells.txt', 'w').write('\n'.join(f'c{i}' for i in range(Ytgt.shape[0])))
        t0 = time.time()
        r = subprocess.run([RSCRIPT, f'{HERE}/R/rctd_split.R', wd, str(ncores)],
                           capture_output=True, text=True)
        open(f'{wd}/R.log', 'w').write(r.stdout + r.stderr)
        if r.returncode != 0:
            raise RuntimeError(f'RCTD/SPLIT failed in {wd}:\n' + r.stderr[-2000:])
        open(f'{wd}/runtime.txt', 'w').write(str(time.time() - t0))
    w = pd.read_csv(f'{wd}/rctd_weights.csv').set_index('cell')
    cells = [f'c{i}' for i in range(Ytgt.shape[0])]
    w = w.reindex(cells)
    P = sio.mmread(f'{wd}/split_purified.mtx').tocsr().T.toarray()
    pc = open(f'{wd}/split_cells.txt').read().split()
    pg = open(f'{wd}/split_genes.txt').read().split()
    Pfull = Ytgt.astype(float).copy()            # cells RCTD dropped stay uncorrected
    gidx = pd.Index(genes).get_indexer(pg); cidx = [int(c[1:]) for c in pc]
    Pfull[np.ix_(cidx, gidx)] = P
    Rsp = pd.read_csv(f'{wd}/split_reference.csv', index_col=0)
    if Rsp.shape[0] == len(genes):
        Rsp = Rsp.T
    rt = float(open(f'{wd}/runtime.txt').read())
    return w, Pfull, Rsp, rt


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('h5ad'); ap.add_argument('outdir')
    ap.add_argument('--types', required=True); ap.add_argument('--phases', required=True)
    ap.add_argument('--seeds', type=int, default=3)
    ap.add_argument('--conditions', default=None, help='subset of condition names')
    ap.add_argument('--det_mean', type=float, default=0.3)
    ap.add_argument('--purity', type=float, default=0.8)
    ap.add_argument('--ncores', type=int, default=2)
    ap.add_argument('--refmodes', default='matched,mismatched',
                    help="any of matched, mismatched, pooled (pooled = reference donors of both phases)")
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
    X = X[:, keepg]; genes = list(np.asarray(A.var_names)[keepg])
    print(f'cells={X.shape[0]} genes={X.shape[1]}', flush=True)

    rows, alpha_rows, lfc_rows, donor_rows = [], [], [], []
    for seed in range(args.seeds):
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
        Xthin[tgt] = rng.binomial(X[tgt].astype(np.int64), det_p[None, :])   # saved right after thinning
        obs_t = obs[tgt].reset_index(drop=True)
        for cond, thinned, cmean in CONDITIONS:
            if args.conditions and cond not in args.conditions.split(','):
                continue
            Xc = np.zeros_like(X, dtype=float); Y = np.zeros_like(X, dtype=float); c = np.zeros(len(obs))
            Xc[tgt] = Xthin[tgt] if thinned else X[tgt]          # clean target for scoring
            Y[tgt], c[tgt] = contaminate(Xc[tgt], obs_t, types, cmean, seed)
            for refmode in args.refmodes.split(','):
                # --- stage 0 per target phase: RCTD + SPLIT on val+test cells -----
                out = {m: np.zeros_like(Y) for m in ['split']}
                stage0 = {}
                rt_split = {}
                for ph in phases:
                    rph = ph if refmode == 'matched' else [p for p in phases if p != ph][0]
                    rm = ref_m if refmode == 'pooled' else ref_m & (obs.phase == rph).values
                    tm = tgt & (obs.phase == ph).values
                    wd = os.path.join(args.outdir, 'rctd', f's{seed}_{cond}_{refmode}_{ph}')
                    w, P, Rsp, rt = run_rctd_split(wd, X[rm], obs.cell_type.values[rm], Y[tm], genes,
                                                   args.ncores)
                    out['split'][tm] = P
                    R = Rsp.loc[types, genes].values + 1e-8
                    R = R / R.sum(1, keepdims=True)
                    ok = w.first_type.notna().values
                    p_ = np.where(ok, w.first_type.values, obs.cell_type.values[tm])
                    q_ = np.where(ok, w.second_type.values,
                                  [types[1 - types.index(t)] for t in obs.cell_type.values[tm]])
                    # with two types the secondary is the other type for singlets too
                    q_ = np.array([qq if qq != pp and qq in types else types[1 - types.index(pp)]
                                   for pp, qq in zip(p_, q_)])
                    a0 = np.where(ok, w.w_first.values / (w.w_first.values + w.w_second.values), 0.99)
                    stage0[ph] = dict(tm=tm, p=p_, q=q_, a0=np.clip(a0, 1e-4, 1 - 1e-4), R=R)
                    rt_split[ph] = rt
                    print(f'  RCTD seed={seed} {cond} {refmode} {ph}: {rt:.0f}s, '
                          f'type acc={np.mean(p_ == obs.cell_type.values[tm]):.3f}', flush=True)

                def run_adapt(method, t2, split_name):
                    res = np.zeros_like(Y); alpha = np.ones(len(obs))
                    for ph in phases:
                        s = stage0[ph]
                        sel = obs.donor.isin(sum([donors[p][split_name] for p in phases], [])).values[s['tm']]
                        Yp, a, _ = run_method(Y[s['tm']][sel], s['p'][sel], s['q'][sel], types, s['R'],
                                              method, t2, args.purity, a0=s['a0'][sel])
                        idx = np.where(s['tm'])[0][sel]
                        res[idx] = Yp; alpha[idx] = a
                    return res, alpha

                def score(Ypur, split_name):
                    m = obs.donor.isin(sum([donors[p][split_name] for p in phases], [])).values
                    return evaluate(Xc[m], Ypur[m], obs[m].reset_index(drop=True), types, phases,
                                    pgenes, markers), m

                val_scores, bests = {}, {}
                for rm_ in ['reg', 'reg_mix']:
                    vs = {}
                    for t2 in TAU_GRID:
                        Yv, _ = run_adapt(rm_, t2, 'val')
                        vs[t2] = score(Yv, 'val')[0]      # (mae, lfc, resid)
                    val_scores[rm_] = vs
                    bests[rm_] = min(vs, key=lambda k: vs[k][1])
                best = bests['reg']

                for method in METHODS:
                    t0 = time.time()
                    if method == 'uncorrected':
                        Yt, alpha = Y, np.ones(len(obs))
                    elif method == 'split':
                        Yt = out['split']
                        alpha = np.ones(len(obs))
                        for ph in phases:
                            alpha[np.where(stage0[ph]['tm'])[0]] = stage0[ph]['a0']
                    else:
                        Yt, alpha = run_adapt(method, bests.get(method, best), 'test')
                    dt = time.time() - t0 + (sum(rt_split.values()) if method != 'uncorrected' else 0)
                    (mae, lfc, resid), m = score(Yt, 'test')
                    est, tru = 1 - alpha[m], c[m]
                    rows.append(dict(seed=seed, cond=cond, thinned=thinned, cmean=cmean, ref=refmode, method=method,
                                     tau2=bests.get(method), mae=mae, lfc_err=lfc,
                                     resid=resid, runtime_s=dt,
                                     frac_mae=float(np.abs(est - tru).mean()) if method != 'uncorrected' else None,
                                     frac_r=float(np.corrcoef(est, tru)[0, 1]) if method != 'uncorrected' and cmean > 0 else None,
                                     type_acc=float(np.mean(np.concatenate([stage0[ph]['p'] for ph in phases]) ==
                                                            np.concatenate([obs.cell_type.values[stage0[ph]['tm']] for ph in phases])))))
                    dm = donor_attenuation(Xc[m], Y[m], Yt[m], obs[m].reset_index(drop=True), types, phases,
                                           pg_type, markers)
                    donor_rows.append(dm.assign(seed=seed, cond=cond, thinned=thinned, cmean=cmean, ref=refmode, method=method))
                    if seed == 0 and method != 'uncorrected':
                        alpha_rows.append(pd.DataFrame(dict(cond=cond, cmean=cmean, ref=refmode, method=method,
                                                            true=tru, est=est,
                                                            cell_type=obs.cell_type.values[m])))
                rows.append(dict(seed=seed, cond=cond, thinned=thinned, cmean=cmean, ref=refmode, method='val_scores', tau2=best,
                                 extra=json.dumps({m_: {str(k): v for k, v in vs.items()} for m_, vs in val_scores.items()})))
                pd.DataFrame(rows).to_csv(os.path.join(args.outdir, 'results.csv'), index=False)
                pd.concat(donor_rows).to_csv(os.path.join(args.outdir, 'donor_metrics.csv'), index=False)
                print(f'seed={seed} {cond} {refmode} tau2*={bests}', flush=True)
        json.dump({'donors': {ph: {k: list(map(str, v)) for k, v in d.items()} for ph, d in donors.items()},
                   'phase_genes': [genes[i] for i in pgenes],
                   'markers': {t: [genes[i] for i in markers[t]] for t in types}},
                  open(os.path.join(args.outdir, f'split_seed{seed}.json'), 'w'), indent=1)
    pd.DataFrame(rows).to_csv(os.path.join(args.outdir, 'results.csv'), index=False)
    if alpha_rows:
        pd.concat(alpha_rows).to_csv(os.path.join(args.outdir, 'alpha_seed0.csv.gz'), index=False)
    print('done', flush=True)


if __name__ == '__main__':
    main()
