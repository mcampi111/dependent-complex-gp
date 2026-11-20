"""Core routines for dependent complex Gaussian processes.

Discrete time with unit sampling rate: frequencies live in [-0.5, 0.5].
Every model is specified by its cross-spectral matrix S(omega) on a fine
frequency grid. Covariances and their Hilbert transforms are obtained by
numerical integration of the spectra, so any multi-output prior can be used.

Conventions (as in the paper):
  X_m(t) = int exp(2 pi i w t) dPhi_m(w)
  k_{mm'}(tau) = E[X_m(t + tau) X_m'(t)] = int S_{mm'}(w) exp(2 pi i w tau) dw
  Y_m has increments -i sgn(w) dPhi_m + dPhi_eps_m
  E[Y_m(t + tau) X_m'(t)] = int (-i sgn w) S_{mm'}(w) exp(2 pi i w tau) dw
"""

import numpy as np
from scipy.linalg import cho_factor, cho_solve, toeplitz

FREQ = np.linspace(-0.5, 0.5, 8193)[:-1]
DW = FREQ[1] - FREQ[0]


def gauss_bump(mu, sd, var):
    """Even spectral density of a spectral-mixture component with total power var."""
    g = lambda c: np.exp(-0.5 * ((FREQ - c) / sd) ** 2) / (np.sqrt(2 * np.pi) * sd)
    s = 0.5 * (g(mu) + g(-mu))
    return var * s / (s.sum() * DW)


def cross_spectrum(s1, s2, gamma, theta=0.0):
    """Cross-spectral density with coherence gamma and phase theta (odd in w)."""
    return gamma * np.sqrt(s1 * s2) * np.exp(1j * theta * np.sign(FREQ))


def lag_function(spec, lags):
    """k(tau) = int spec(w) exp(2 pi i w tau) dw, returned as a real array."""
    e = np.exp(2j * np.pi * np.outer(lags, FREQ))
    return np.real(e @ spec) * DW


def hilbert_lag_function(spec, lags):
    """Lag function of (-i sgn w) spec(w)."""
    return lag_function(-1j * np.sign(FREQ) * spec, lags)


def toeplitz_from_lags(k_pos, k_neg):
    """Matrix A[t, s] = k(t - s) from k at lags 0..N-1 (k_pos) and 0..-(N-1) (k_neg)."""
    return toeplitz(k_pos, k_neg)


class DependentCGP:
    """M latent components with cross-spectral matrix S (M x M x F)."""

    def __init__(self, S, noise_var, resid=None):
        self.S = S
        self.M = S.shape[0]
        self.noise_var = noise_var
        self.resid = resid  # residual spectra, list of M densities or None

    def _blocks(self, N):
        n = np.arange(N)
        cache = {}
        for a in range(self.M):
            for b in range(self.M):
                s = self.S[a, b]
                kp, kn = lag_function(s, n), lag_function(s, -n)
                hp, hn = hilbert_lag_function(s, n), hilbert_lag_function(s, -n)
                cache[(a, b)] = (toeplitz_from_lags(kp, kn), toeplitz_from_lags(hp, hn))
        return cache

    def fit(self, x):
        N = len(x)
        self.N = N
        self.blocks = self._blocks(N)
        Kxx = sum(self.blocks[(a, b)][0] for a in range(self.M) for b in range(self.M))
        Kxx = Kxx + self.noise_var * np.eye(N)
        self.cf = cho_factor(Kxx, lower=True)
        self.alpha = cho_solve(self.cf, x)
        return self

    def component(self, m):
        """Posterior mean and covariance of (X_m, Y_m) on the grid (2N vector)."""
        C = sum(self.blocks[(m, b)][0] for b in range(self.M))  # Cov(X_m, x)
        D = sum(self.blocks[(m, b)][1] for b in range(self.M))  # Cov(Y_m, x)
        G = np.vstack([C, D])
        mean = G @ self.alpha
        Kmm, Hmm = self.blocks[(m, m)]
        Kyy = Kmm.copy()
        if self.resid is not None:
            n = np.arange(self.N)
            r = self.resid[m]
            Kyy = Kyy + toeplitz_from_lags(lag_function(r, n), lag_function(r, -n))
        prior = np.block([[Kmm, Hmm.T], [Hmm, Kyy]])
        cov = prior - G @ cho_solve(self.cf, G.T)
        return mean, 0.5 * (cov + cov.T)


def sample_components(S, N, rng, n_draws=1):
    """Draw jointly Gaussian components with cross-spectral matrix S."""
    M = S.shape[0]
    n = np.arange(N)
    big = np.zeros((M * N, M * N))
    for a in range(M):
        for b in range(M):
            s = S[a, b]
            big[a * N:(a + 1) * N, b * N:(b + 1) * N] = toeplitz_from_lags(
                lag_function(s, n), lag_function(s, -n))
    big = 0.5 * (big + big.T) + 1e-9 * np.eye(M * N)
    L = np.linalg.cholesky(big)
    z = rng.standard_normal((M * N, n_draws))
    return (L @ z).reshape(M, N, n_draws)


def posterior_amplitude_samples(mean, cov, n_samples, rng):
    """Samples of the instantaneous amplitude sqrt(X^2 + Y^2) from the posterior."""
    N = len(mean) // 2
    w, V = np.linalg.eigh(cov)
    w = np.clip(w, 0, None)
    z = rng.standard_normal((2 * N, n_samples))
    draws = mean[:, None] + V @ (np.sqrt(w)[:, None] * z)
    return np.sqrt(draws[:N] ** 2 + draws[N:] ** 2)


def theory_D11(S, noise_var):
    """Posterior variance density of component 1 given the noisy sum (Prop. 4)."""
    S11, S22, S12 = S[0, 0].real, S[1, 1].real, S[0, 1]
    s = S11 + S22 + 2 * S12.real + noise_var
    return S11 - np.abs(S11 + S12) ** 2 / s
