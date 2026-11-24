"""Baselines for item 27: synchrosqueezing and the probabilistic filter bank.

* Synchrosqueezed STFT (Daubechies et al. 2011; ssqueezepy implementation): ridges are
  extracted from |T_x| with a smoothness penalty, each mode is reconstructed by inverting
  the transform over a band around its ridge; amplitude is the modulus of the analytic
  signal of the mode and instantaneous frequency is the ridge frequency.
* Probabilistic filter bank (Turner and Sahani 2014): each component is the real part of a
  circular complex AR(1) process z_t = lambda e^{i w} z_{t-1} + noise, observed as a sum in
  white noise. The real part has covariance v lambda^|tau| cos(w tau) and the imaginary
  part has cross-covariance E[y_t x_s] = v lambda^|t-s| sin(w (t-s)). Hyperparameters by
  maximum likelihood; the posterior of (x_m, y_m) is computed by dense Gaussian
  conditioning, which gives the same result as the Kalman smoother.
"""
import numpy as np
from scipy.linalg import toeplitz, cho_factor, cho_solve
from scipy.optimize import minimize
from scipy.signal import hilbert
from ssqueezepy import ssq_stft, issq_stft
from ssqueezepy.ridge_extraction import extract_ridges


# ---------------------------------------------------------------- synchrosqueezing
def sst_modes(x, fs=1.0, n_ridges=1, band=None, bw_bins=4, penalty=20.0):
    """Return list of (mode, amplitude, inst_freq) sorted by decreasing mean ridge frequency."""
    Tx, _, freqs, *_ = ssq_stft(x)
    freqs = np.asarray(freqs) * fs
    T = Tx.copy()
    if band is not None:
        out = (freqs < band[0]) | (freqs > band[1])
        T[out] = 0
    ridx = extract_ridges(T, freqs, penalty=penalty, n_ridges=n_ridges, bw=bw_bins,
                          transform="stft")
    ridx = np.atleast_2d(np.asarray(ridx).T if np.asarray(ridx).ndim == 2 else ridx)
    if ridx.shape[0] == len(x):
        ridx = ridx.T
    modes = []
    nb = len(freqs)
    for r in ridx:
        mask = np.zeros_like(Tx, dtype=bool)
        for t, k in enumerate(r):
            mask[max(k - bw_bins, 0):min(k + bw_bins + 1, nb), t] = True
        Tm = np.where(mask, Tx, 0)
        mode = np.real(issq_stft(Tm))
        modes.append((mode, np.abs(hilbert(mode)), freqs[r]))
    modes.sort(key=lambda m: -np.mean(m[2]))
    return modes


# ---------------------------------------------------------------- probabilistic filter bank
def _pfb_kernels(params, n):
    tau = np.arange(n)
    ks, hs = [], []
    for mu, lam, v in zip(*params[:3]):
        env = v * lam ** tau
        ks.append(env * np.cos(2 * np.pi * mu * tau))
        hs.append(env * np.sin(2 * np.pi * mu * tau))
    return ks, hs


def _unpack(p, M, fmax):
    mu = fmax / (1 + np.exp(-p[0:M]))
    lam = 1 / (1 + np.exp(-p[M:2 * M]))
    v = np.exp(p[2 * M:3 * M])
    noise = np.exp(p[3 * M])
    return mu, lam, v, noise


def _nll(p, x, M, fmax):
    mu, lam, v, noise = _unpack(p, M, fmax)
    ks, _ = _pfb_kernels((mu, lam, v), len(x))
    K = toeplitz(sum(ks)) + (noise + 1e-8) * np.eye(len(x))
    try:
        cf = cho_factor(K, lower=True)
    except np.linalg.LinAlgError:
        return 1e10
    return 0.5 * x @ cho_solve(cf, x) + np.log(np.diag(cf[0])).sum()


def pfb_fit(x, centres, fmax=0.5, lams=(0.97, 0.9, 0.995), mu_bounds=None):
    """ML fit of a probabilistic filter bank with len(centres) channels (frequencies in cycles/sample)."""
    M = len(centres)
    logit = lambda u: np.log(u / (1 - u))
    best = None
    for l0 in lams:
        p0 = np.concatenate([logit(np.clip(np.asarray(centres) / fmax, 1e-3, 1 - 1e-3)),
                             np.full(M, logit(l0)), np.log(np.full(M, x.var() / M)),
                             [np.log(0.01 * x.var())]])
        bounds = ([(-9, 9)] * M if mu_bounds is None else
                  [tuple(logit(np.clip(np.array(b) / fmax, 1e-4, 1 - 1e-4))) for b in mu_bounds])
        bounds += [(logit(0.5), logit(0.9995))] * M + [(-12, 8)] * M + [(-16, 4)]
        r = minimize(_nll, p0, args=(x, M, fmax), method="L-BFGS-B", bounds=bounds,
                     options={"maxiter": 400})
        if best is None or r.fun < best.fun:
            best = r
    return _unpack(best.x, M, fmax)


def pfb_posterior(x, params, m):
    """Posterior mean (2N) and covariance (2N x 2N) of (x_m, y_m) given the sum."""
    mu, lam, v, noise = params
    n = len(x)
    ks, hs = _pfb_kernels((mu, lam, v), n)
    K = toeplitz(sum(ks)) + noise * np.eye(n)
    cf = cho_factor(K, lower=True)
    Kxx = toeplitz(ks[m])
    # E[y_t x_s] = v lam^|t-s| sin(w (t-s)): antisymmetric Toeplitz
    Hyx = toeplitz(hs[m], -hs[m])
    G = np.vstack([Kxx, Hyx])
    mean = G @ cho_solve(cf, x)
    prior = np.block([[Kxx, Hyx.T], [Hyx, Kxx]])
    cov = prior - G @ cho_solve(cf, G.T)
    return mean, 0.5 * (cov + cov.T)


def draws(mean, cov, n, rng):
    w, V = np.linalg.eigh(cov)
    return mean[:, None] + V @ (np.sqrt(np.clip(w, 0, None))[:, None] * rng.standard_normal((len(mean), n)))


def amp_if(d, fs=1.0):
    N = d.shape[0] // 2
    X, Y = d[:N], d[N:]
    ph = np.unwrap(np.arctan2(Y, X), axis=0)
    return np.sqrt(X ** 2 + Y ** 2), np.gradient(ph, axis=0) * fs / (2 * np.pi)
