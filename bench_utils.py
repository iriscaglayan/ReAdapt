"""Shared benchmark pieces: log-normalization, donor splits, phase genes, contaminant markers and the
evaluation metrics (phase error, residual spillover). Used by run_benchmark.py, run_decontx.py and analysis/."""
import numpy as np
from radapt import reference_profiles  # noqa: F401  (re-exported for run_benchmark.py, run_decontx.py, analysis/)

TAU_GRID = [0.01, 0.05, 0.2, 1.0]


def lognorm(X):
    n = X.sum(1, keepdims=True) + 1e-9
    return np.log1p(X / n * 1e4)


def split_donors(obs, phases, rng, frac=(0.4, 0.2, 0.4)):
    out = {}
    for ph in phases:
        d = np.array(sorted(obs.loc[obs.phase == ph, 'donor'].unique()))
        rng.shuffle(d)
        n = len(d); nr = max(1, round(frac[0] * n)); nv = max(1, round(frac[1] * n))
        out[ph] = {'ref': list(d[:nr]), 'val': list(d[nr:nr + nv]), 'test': list(d[nr + nv:])}
    return out


def phase_genes(X, obs, types, phases, n_top=50):
    """Phase-associated genes per type from reference donors (|LFC| of log-normalized means)."""
    L = lognorm(X); genes = set(); lfc_ref = {}
    for t in types:
        m0 = (obs.cell_type == t).values & (obs.phase == phases[0]).values
        m1 = (obs.cell_type == t).values & (obs.phase == phases[1]).values
        expr = (L[m0].mean(0) > 0.1) | (L[m1].mean(0) > 0.1)
        lfc = L[m1].mean(0) - L[m0].mean(0)
        lfc[~expr] = 0
        top = np.argsort(-np.abs(lfc))[:n_top]
        genes |= set(top.tolist()); lfc_ref[t] = lfc
    return np.array(sorted(genes))


def contaminant_markers(R, types, n_top=20):
    """For each primary type p, markers of the contaminant q (high in q, low in p)."""
    out = {}
    for i, p in enumerate(types):
        q = 1 - i
        ratio = np.log(R[q] + 1e-6) - np.log(R[i] + 1e-6)
        ratio[R[q] < np.quantile(R[q], 0.5)] = -np.inf
        out[p] = np.argsort(-ratio)[:n_top]
    return out


def donor_lfc(L, obs, types, phases, genes):
    """Within-type phase LFC from donor-level averages."""
    res = {}
    for t in types:
        means = []
        for ph in phases:
            m = (obs.cell_type == t).values & (obs.phase == ph).values
            dm = [L[m & (obs.donor == d).values][:, genes].mean(0) for d in obs.donor[m].unique()]
            means.append(np.mean(dm, 0))
        res[t] = means[1] - means[0]
    return res


def evaluate(Xc, Ypur, obs, types, phases, pgenes, markers):
    Lc, Lp = lognorm(Xc), lognorm(Ypur)
    mae = np.abs(Lp - Lc).mean()
    lc, lp = donor_lfc(Lc, obs, types, phases, pgenes), donor_lfc(Lp, obs, types, phases, pgenes)
    lfc_err = np.mean([np.abs(lp[t] - lc[t]).mean() for t in types])
    resid = []
    for t in types:
        m = (obs.cell_type == t).values
        resid.append(np.clip(Lp[m][:, markers[t]] - Lc[m][:, markers[t]], 0, None).mean())
    return mae, lfc_err, float(np.mean(resid))
