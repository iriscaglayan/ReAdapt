"""Per-donor phase-signal attenuation: how much a method moves each donor's known phase signal.

phase score of a cell (true type t) = mean over type-t phase genes of dir_g * logexpr_g,
dir_g = sign of the reference-donor phase LFC (phase2 - phase1).
gap_t = clean donor-mean score (phase2) - clean donor-mean score (phase1)
attenuation_d = fraction of gap_t lost for donor d (positive = signal pulled toward the other phase):
    phase2 donor: -(score_method - score_clean)/gap ; phase1 donor: +(score_method - score_clean)/gap
Also records fraction of counts removed overall, on phase genes, and on contaminant markers.
"""
import numpy as np, pandas as pd

def lognorm(X):
    return np.log1p(X / (X.sum(1, keepdims=True) + 1e-9) * 1e4)

def phase_genes_by_type(X, obs, types, phases, n_top=50):
    L = lognorm(X); out = {}
    for t in types:
        m0 = ((obs.cell_type == t) & (obs.phase == phases[0])).values
        m1 = ((obs.cell_type == t) & (obs.phase == phases[1])).values
        lfc = L[m1].mean(0) - L[m0].mean(0)
        expr = (L[m0].mean(0) > 0.1) | (L[m1].mean(0) > 0.1)
        lfc[~expr] = 0
        top = np.argsort(-np.abs(lfc))[:n_top]
        out[t] = (top, np.sign(lfc[top]))
    return out

def donor_attenuation(Xc, Yobs, Ypur, obs, types, phases, pg_type, markers):
    Lc, Lp = lognorm(Xc), lognorm(Ypur)
    rows = []
    for t in types:
        g, d = pg_type[t]
        sc = (Lc[:, g] * d).mean(1); sp_ = (Lp[:, g] * d).mean(1)
        mt = (obs.cell_type == t).values
        dmean = obs[mt].assign(sc=sc[mt]).groupby('donor').sc.mean()
        ph_of = obs[mt].groupby('donor').phase.first()
        gap = dmean[ph_of == phases[1]].mean() - dmean[ph_of == phases[0]].mean()
        for donor in dmean.index:
            md = mt & (obs.donor == donor).values
            shift = sp_[md].mean() - sc[md].mean()
            sign = -1 if ph_of[donor] == phases[1] else 1
            rem = lambda cols: 1 - Ypur[md][:, cols].sum() / max(Yobs[md][:, cols].sum(), 1e-9)
            allg = np.arange(Xc.shape[1])
            rows.append(dict(cell_type=t, donor=donor, phase=ph_of[donor], n_cells=int(md.sum()),
                             gap=gap, shift=shift, attenuation=sign * shift / gap,
                             removed_all=rem(allg), removed_phase=rem(g),
                             removed_nonphase=rem(np.setdiff1d(allg, g)),
                             removed_markers=rem(markers[t]),
                             spill_added=float((Yobs[md] - Xc[md]).sum()),
                             spill_removed_frac=float((Yobs[md] - Ypur[md]).sum() / max((Yobs[md] - Xc[md]).sum(), 1e-9)),
                             mae_vs_clean=float(np.abs(Lp[md] - Lc[md]).mean()),
                             count_err_vs_clean=float(np.abs(Ypur[md] - Xc[md]).sum() / max(Xc[md].sum(), 1e-9))))
    return pd.DataFrame(rows)
