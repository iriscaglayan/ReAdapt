"""Regularized reference adaptation for decontamination (SPLIT extension).

Core pieces:
  - reference_profiles: pseudobulk reference r_kg (normalized to sum 1)
  - fit_adapted: penalized Poisson fit  log mu_kg = log r_kg + gamma_g + delta_kg,
                 delta_kg ~ N(0, tau2), on high-purity cells with z_i fixed
  - fit_alpha: per-cell primary-type fraction under y ~ Pois(n * (a r_p + (1-a) r_q))
  - purify: SPLIT-style reallocation  y_pur = y * a r_p / (a r_p + (1-a) r_q)
"""
import numpy as np

EPS = 1e-9


def reference_profiles(X, types, type_names, pseudo=0.5):
    """X: cells x genes counts (dense). Returns K x G profiles summing to 1."""
    R = np.zeros((len(type_names), X.shape[1]))
    for k, t in enumerate(type_names):
        s = X[types == t].sum(0) + pseudo
        R[k] = s / s.sum()
    return R


def fit_alpha(Y, Rp, Rq, n_iter=60, a0=0.9):
    """EM for per-cell mixing weight. Y: cells x genes; Rp, Rq: cells x genes (or 1 x genes)."""
    a = np.broadcast_to(np.asarray(a0, float), (Y.shape[0],)).copy()
    n = Y.sum(1) + EPS
    for _ in range(n_iter):
        num = a[:, None] * Rp
        frac = num / (num + (1 - a[:, None]) * Rq + EPS)
        a = np.clip((Y * frac).sum(1) / n, 1e-4, 1 - 1e-4)
    return a


def purify(Y, a, Rp, Rq):
    num = a[:, None] * Rp
    frac = num / (num + (1 - a[:, None]) * Rq + EPS)
    return Y * frac


def fit_adapted(S, N, R, pi, tau2, n_newton=50):
    """Penalized Poisson MLE, vectorized over genes.

    S: K x G summed counts of high-purity cells per type
    N: K     summed library sizes per type
    R: K x G reference profiles
    pi: K    cell-type proportions (for centring sum_k pi_k delta_kg = 0)
    tau2: 0 -> shared shift only; np.inf -> free refit; else penalized
    Returns adapted profiles (K x G, rows sum to 1), gamma (G), delta (K x G).
    """
    K, G = S.shape
    W0 = N[:, None] * R
    if tau2 == 0:
        gamma = np.log((S.sum(0) + 0.5) / W0.sum(0))
        delta = np.zeros((K, G))
    elif np.isinf(tau2):
        eta = np.log((S + 0.5) / W0)
        gamma = (pi[:, None] * eta).sum(0)
        delta = eta - gamma
    else:
        gamma = np.log((S.sum(0) + 0.5) / W0.sum(0))
        delta = np.zeros((K, G))
        for _ in range(n_newton):
            w = W0 * np.exp(gamma + delta)                    # K x G
            g_d = S - w - delta / tau2                        # K x G
            g_g = (S - w).sum(0)                              # G
            # Hessian of negative objective (positive definite), batched over genes
            H = np.zeros((G, K + 1, K + 1))
            idx = np.arange(K)
            H[:, idx, idx] = (w + 1 / tau2).T
            H[:, idx, K] = w.T
            H[:, K, idx] = w.T
            H[:, K, K] = w.sum(0)
            grad = np.concatenate([g_d.T, g_g[:, None]], axis=1)   # G x (K+1)
            step = np.linalg.solve(H, grad[..., None])[..., 0]
            step = np.clip(step, -2, 2)
            delta = delta + step[:, :K].T
            gamma = gamma + step[:, K]
            if np.abs(step).max() < 1e-6:
                break
        shift = (pi[:, None] * delta).sum(0)                  # centring constraint
        delta = delta - shift
        gamma = gamma + shift
    M = R * np.exp(gamma + delta)
    M = M / M.sum(1, keepdims=True)
    return M, gamma, delta


def run_method(Yobs, ptype, qtype, type_names, Rref, method, tau2=None,
               purity_thr=0.8, pi=None, a0=None, n_em=5):
    """Full 3-stage pipeline on one target set.

    Yobs: cells x genes observed counts; ptype/qtype: primary/secondary type names
    from the initial RCTD doublet call; a0: RCTD primary-type weight (stage 0).
    method in {'uncorrected','fixed','shared','free','reg'}.
    Returns purified counts, estimated alpha, adapted profiles.
    """
    if method == 'uncorrected':
        return Yobs.astype(float), np.ones(Yobs.shape[0]), Rref
    kidx = {t: i for i, t in enumerate(type_names)}
    pi_ = np.array([kidx[t] for t in ptype])
    qi_ = np.array([kidx[t] for t in qtype])
    if a0 is None:   # fallback: EM fit with fixed reference profiles
        a0 = fit_alpha(Yobs, Rref[pi_], Rref[qi_])
    if method == 'fixed':
        return purify(Yobs, a0, Rref[pi_], Rref[qi_]), a0, Rref
    mix = method.endswith('_mix')
    base = method[:-4] if mix else method
    t2 = {'shared': 0.0, 'free': np.inf, 'reg': tau2}[base]
    K, G = Rref.shape
    if pi is None:
        pi = np.bincount(pi_, minlength=K) / len(pi_)
    keep = a0 >= purity_thr
    if not mix:
        # stage 1: adapt profiles on high-purity cells, treating them as pure
        S = np.zeros((K, G)); N = np.zeros(K)
        for k in range(K):
            m = keep & (pi_ == k)
            if m.sum() < 5:      # fall back to all cells of the type
                m = pi_ == k
            S[k] = Yobs[m].sum(0)
            N[k] = Yobs[m].sum()
        M, gamma, delta = fit_adapted(S, N, Rref, pi, t2)
        a = fit_alpha(Yobs, M[pi_], M[qi_])
    else:
        # contamination-aware stage 1 (EM): split each high-purity cell's counts between
        # primary and secondary type using current profiles and weights, then refit profiles
        M, a = Rref.copy(), a0.copy()
        n = Yobs.sum(1)
        for _ in range(n_em):
            num = a[:, None] * M[pi_]
            frac = num / (num + (1 - a[:, None]) * M[qi_] + EPS)
            S = np.zeros((K, G)); N = np.zeros(K)
            for k in range(K):
                mp = keep & (pi_ == k); mq = keep & (qi_ == k)
                S[k] = (Yobs[mp] * frac[mp]).sum(0) + (Yobs[mq] * (1 - frac[mq])).sum(0)
                N[k] = (n[mp] * a[mp]).sum() + (n[mq] * (1 - a[mq])).sum()
            M, gamma, delta = fit_adapted(S, N, Rref, pi, t2)
            a = fit_alpha(Yobs, M[pi_], M[qi_], a0=a)
    # stage 2 done above: alpha refit with adapted profiles
    # stage 3: purification
    return purify(Yobs, a, M[pi_], M[qi_]), a, M
