"""Multivariate empirical mode decomposition (Rehman and Mandic, 2010).

For a P-variate signal, the local mean is the average over a set of directions on
the unit sphere of the multivariate envelopes obtained by interpolating the whole
signal at the maxima of its projection on each direction. For P = 2 the
directions are equally spaced on the circle. Sifting uses a fixed number of
iterations per mode, a common stopping rule.
"""
import numpy as np
from scipy.interpolate import CubicSpline


def _directions(P, ndir, rng=None):
    if P == 2:
        th = 2 * np.pi * np.arange(ndir) / ndir
        return np.column_stack([np.cos(th), np.sin(th)])
    rng = rng or np.random.default_rng(0)
    d = rng.standard_normal((ndir, P))
    return d / np.linalg.norm(d, axis=1, keepdims=True)


def _local_maxima(p):
    return np.where((p[1:-1] > p[:-2]) & (p[1:-1] >= p[2:]))[0] + 1


def _mean_envelope(X, D):
    n = X.shape[0]
    t = np.arange(n)
    acc, used = np.zeros_like(X), 0
    for d in D:
        idx = _local_maxima(X @ d)
        if len(idx) < 2:
            continue
        knots = np.unique(np.concatenate([[0], idx, [n - 1]]))
        acc += CubicSpline(knots, X[knots], axis=0)(t)
        used += 1
    if used < len(D) // 2:
        return None
    return acc / used


def memd(X, ndir=64, max_imf=10, nsift=10):
    """X: (n, P). Returns a list of IMFs, each (n, P), and the residual."""
    X = np.asarray(X, float)
    D = _directions(X.shape[1], ndir)
    r = X.copy()
    imfs = []
    for _ in range(max_imf):
        if _mean_envelope(r, D) is None:
            break
        h = r.copy()
        for _ in range(nsift):
            m = _mean_envelope(h, D)
            if m is None:
                break
            h = h - m
        imfs.append(h)
        r = r - h
    return imfs, r


if __name__ == "__main__":
    n = 600
    t = np.arange(n)
    a = np.cos(2 * np.pi * 0.05 * t)
    b = np.cos(2 * np.pi * 0.01 * t)
    X = np.column_stack([a + b, 0.5 * a + 2 * b])
    imfs, r = memd(X)
    for k, h in enumerate(imfs[:3]):
        print(k, np.corrcoef(h[50:-50, 0], a[50:-50])[0, 1], np.corrcoef(h[50:-50, 1], b[50:-50])[0, 1])
