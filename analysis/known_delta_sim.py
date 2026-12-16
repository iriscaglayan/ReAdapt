"""Simulation with known (planted) shifts, Results 3.6 and Methods 2.8.
Writes results/known_delta_runs.csv and results/known_delta_summary.csv. Takes about 40 minutes on 2 cores."""
import os, sys
os.makedirs("results/paper_figs", exist_ok=True); os.chdir("results")   # run from the repository root
sys.path.insert(0, "..")
# ---- step 1 ----
import sys, numpy as np, pandas as pd, anndata as ad, scipy.sparse as sp
sys.path.insert(0, '..')
import importlib, radapt; importlib.reload(radapt)
from radapt import reference_profiles, run_method, fit_alpha

A = ad.read_h5ad('../heca_subset.h5ad')
X = A.X.toarray() if sp.issparse(A.X) else np.asarray(A.X)
types = sorted(A.obs.cell_type.unique().tolist())
ct = A.obs.cell_type.values
R = reference_profiles(X, ct, types)            # pooled reference, K x G
K, G = R.shape
libs = {t: X[ct == t].sum(1) for t in types}
ncell = {t: int((ct == t).sum()) for t in types}
print(types, ncell, G, {t: int(np.median(v)) for t, v in libs.items()})

# ---- step 2 ----
def simulate(s, seed, frac_planted=0.05, cmean=0.10):
    rng = np.random.default_rng(seed)
    pi = np.array([ncell[t] for t in types], float); pi /= pi.sum()
    delta = np.zeros((K, G)); planted = np.zeros((K, G), bool)
    for k in range(K):
        expr = np.where(R[k] > np.quantile(R[k], 0.5))[0]            # detectable genes
        idx = rng.choice(expr, int(frac_planted * G), replace=False)
        planted[k, idx] = True
        delta[k, idx] = rng.normal(0, s, idx.size) if s > 0 else 0
    delta -= (pi[:, None] * delta).sum(0)                              # same centring as the model
    Mt = R * np.exp(delta); Mt /= Mt.sum(1, keepdims=True)
    p_, n_, c_ = [], [], []
    for k, t in enumerate(types):
        p_ += [k] * ncell[t]
        n_.append(rng.choice(libs[t], ncell[t]))
    p_ = np.array(p_); q_ = 1 - p_; n_ = np.concatenate(n_)
    c_ = rng.beta(1.5, 1.5 * (1 - cmean) / cmean, p_.size)            # spillover fraction, mean 10%
    own = rng.poisson((n_ * (1 - c_))[:, None] * Mt[p_])
    spill = rng.poisson((n_ * c_)[:, None] * Mt[q_])
    return dict(Y=own + spill, own=own, p=p_, q=q_, c=c_, Mt=Mt, delta=delta, planted=planted, pi=pi)

def contrast(M):            # type-1 minus type-0 log shift vs the reference, median-centred
    d = np.log(M[1] / R[1]) - np.log(M[0] / R[0])
    return d - np.median(d)

def score(sim, M, Ypur):
    keep = (R.min(0) * 2000 > 0.05)                                   # genes with a usable expected count
    dt, de = contrast(sim['Mt']), contrast(M)
    pl = (sim['planted'].any(0)) & keep; nu = (~sim['planted'].any(0)) & keep
    r = np.corrcoef(dt[pl], de[pl])[0, 1] if dt[pl].std() > 0 else np.nan
    slope = (np.polyfit(dt[pl], de[pl], 1)[0]) if dt[pl].std() > 0 else np.nan
    n = sim['Y'].sum(1)
    return dict(r_planted=r, slope_planted=slope,
                rmse_shift=float(np.sqrt(np.mean((de - dt)[keep] ** 2))),
                false_shift=float(np.mean(np.abs(de[nu]))),
                count_err=float((np.abs(Ypur - sim['own']).sum(1) / n).mean()),
                resid_spill=float(((Ypur - sim['own']).clip(min=0).sum(1) / n).mean()))

types_arr = np.array(types)
rows = []
for s in [0.0, 0.5, 1.0]:
    for seed in range(3):
        sim = simulate(s, seed)
        P, Q = types_arr[sim['p']], types_arr[sim['q']]
        a0 = fit_alpha(sim['Y'], R[sim['p']], R[sim['q']])               # stand-in for RCTD weights
        runs = [('SPLIT (fixed reference)', 'fixed', None), ('Shared shift only', 'shared', None),
                ('Naive (no E-step split)', 'reg', 0.05)] + \
               [(f'ReAdapt τ²={t}', 'reg_mix', t) for t in [0.01, 0.05, 0.1]] + [('Unpenalized', 'free_mix', None)]
        for name, meth, t2 in runs:
            Ypur, a, M = run_method(sim['Y'], P, Q, types, R, meth, t2, pi=sim['pi'], a0=a0)
            rows.append(dict(s=s, seed=seed, method=name, **score(sim, M, Ypur)))
        rows.append(dict(s=s, seed=seed, method='Oracle (true profiles)',
                         **score(sim, sim['Mt'], run_method(sim['Y'], P, Q, types, sim['Mt'], 'fixed', a0=a0)[0])))
df = pd.DataFrame(rows)
summ = df.groupby(['s', 'method'], sort=False).mean(numeric_only=True).drop(columns='seed').round(3)
df.to_csv('known_delta_runs.csv', index=False); summ.to_csv('known_delta_summary.csv')
pd.set_option('display.width', 200); print(summ)
