"""Experiment B, near the resolution limit: integrating over the hyperparameters.

The plug-in GP of exp_b_two_tones uses the best of several local optima of the
marginal likelihood. Here the posterior of the high-frequency tone is averaged
over the hyperparameters instead:
  1. every distinct local optimum found from the same starts is kept;
  2. a Laplace approximation (numerical Hessian of the negative log marginal
     likelihood, unconstrained parametrization, flat prior on the box of the
     optimizer bounds) is placed at each, with weight given by its Laplace evidence;
  3. hyperparameters are drawn from this mixture and reweighted by importance
     sampling against the exact marginal likelihood;
  4. the posterior of the tone is the weighted mixture of the conditional
     Gaussian posteriors (mean: weighted mean; variance: weighted mean variance
     plus the variance of the means).
The signals are those of the fine grid of exp_b_two_tones (same random stream),
so the plug-in numbers reproduce the published ones.
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
from scipy.optimize import minimize

sys.argv = [sys.argv[0], "fine"]
sys.path.insert(0, str(Path(__file__).parent))
import exp_b_two_tones as B

OUT = Path(__file__).parent / "results"
BOUNDS = np.array([(-8, 8)] * 2 + [(np.log(5e-4), np.log(0.05))] * 2
                  + [(np.log(1e-4), np.log(50))] * 2 + [(np.log(1e-6), np.log(1))])
NDRAW = 300


def fit_modes(x, rng, n_init=8):
    """Same starts and random stream as B.fit_gp, but every local optimum is returned."""
    N = B.N
    P = np.abs(np.fft.rfft(x * np.hanning(N), n=8 * N)) ** 2
    fgrid = np.fft.rfftfreq(8 * N)
    loc = [k for k in range(1, len(P) - 1) if P[k] >= P[k - 1] and P[k] >= P[k + 1]]
    loc = sorted(loc, key=lambda k: -P[k])[:3]
    peaks = [float(np.clip(fgrid[k], 0.002, 0.45)) for k in loc]
    logit = lambda m: np.log(np.asarray(m) / (0.5 - np.asarray(m)))
    starts = []
    if len(peaks) >= 2:
        starts.append([peaks[0], peaks[1]])
    if len(peaks) >= 3:
        starts.append([peaks[0], peaks[2]])
    starts.append([peaks[0] + 0.5 / N, max(peaks[0] - 0.5 / N, 0.002)])
    starts.append([peaks[0] + 1.0 / N, max(peaks[0] - 1.0 / N, 0.002)])
    while len(starts) < n_init:
        starts.append(list(rng.uniform(0.004, 0.2, 2)))
    out = []
    for m0 in starts:
        p0 = np.concatenate([logit(m0), np.log([0.002, 0.002]), np.log([0.3, 0.3]), [np.log(1e-3)]])
        r = minimize(B.nll, p0, args=(x,), method="L-BFGS-B", bounds=list(map(tuple, BOUNDS)),
                     options={"maxiter": 300})
        out.append((r.fun, r.x))
    return out


def canonical(p):
    """Order the two components by centre, so that label switches are the same mode."""
    q = p.copy()
    if q[0] < q[1]:
        q[[0, 1]], q[[2, 3]], q[[4, 5]] = q[[1, 0]], q[[3, 2]], q[[5, 4]]
    return q


def hessian(f, p, h=1e-3):
    d = len(p)
    H = np.zeros((d, d))
    f0 = f(p)
    for i in range(d):
        for j in range(i, d):
            ei, ej = np.eye(d)[i] * h, np.eye(d)[j] * h
            if i == j:
                H[i, i] = (f(p + ei) - 2 * f0 + f(p - ei)) / h ** 2
            else:
                H[i, j] = H[j, i] = (f(p + ei + ej) - f(p + ei - ej) - f(p - ei + ej) + f(p - ei - ej)) / (4 * h ** 2)
    return H


def integrated_posterior(x, modes, rng):
    f = lambda p: B.nll(p, x)
    # distinct modes
    uniq = []
    for v, p in sorted(modes, key=lambda z: z[0]):
        q = canonical(p)
        if all(np.max(np.abs(q - u[1])) > 0.05 for u in uniq):
            uniq.append((v, q))
    comps = []
    for v, q in uniq:
        H = hessian(f, q)
        w, U = np.linalg.eigh(0.5 * (H + H.T))
        w = np.clip(w, 1e-2, None)                       # flat directions: broad but proper
        cov = (U / w) @ U.T
        logev = -v + 0.5 * np.sum(np.log(2 * np.pi / w))
        comps.append((q, cov, logev))
    le = np.array([c[2] for c in comps])
    pi = np.exp(le - le.max())
    pi /= pi.sum()
    # draws from the mixture, truncated to the box
    draws = []
    while len(draws) < NDRAW:
        k = rng.choice(len(comps), p=pi)
        z = rng.multivariate_normal(comps[k][0], comps[k][1])
        if np.all(z >= BOUNDS[:, 0]) and np.all(z <= BOUNDS[:, 1]):
            draws.append(z)
    draws = np.array(draws)

    def logq(z):
        out = []
        for (q, cov, _), w in zip(comps, pi):
            d = z - q
            Ci = np.linalg.inv(cov)
            out.append(np.log(w) - 0.5 * d @ Ci @ d - 0.5 * np.linalg.slogdet(2 * np.pi * cov)[1])
        return np.logaddexp.reduce(out)

    lw = np.array([-f(z) - logq(z) for z in draws])
    w = np.exp(lw - lw.max())
    w /= w.sum()
    ess = 1.0 / np.sum(w ** 2)
    keep = w > 1e-6 * w.max()
    means, vars_ = [], []
    for z in draws[keep]:
        m, v = B.posterior_high(x, B.unpack(z))
        means.append(m)
        vars_.append(v)
    means, vars_, ww = np.array(means), np.array(vars_), w[keep] / w[keep].sum()
    mean = ww @ means
    var = ww @ vars_ + ww @ (means - mean) ** 2
    return mean, var, dict(n_modes=len(comps), ess=float(ess), top_mode_weight=float(pi.max()))


def run():
    rng = np.random.default_rng(7)          # same stream as exp_b_two_tones fine
    rng_is = np.random.default_rng(99)      # separate stream for the sampling
    t = np.arange(B.N)
    keys = ["plug_err", "plug_cover", "int_err", "int_sd", "int_cover", "plug_sd", "ess", "n_modes"]
    res = {k: np.zeros((len(B.LOG_AMPS), len(B.RATIOS))) for k in keys}
    t0 = time.time()
    for i, la in enumerate(B.LOG_AMPS):
        a = 10 ** la
        for j, f in enumerate(B.RATIOS):
            phi = rng.uniform(0, 2 * np.pi)
            c1 = np.cos(2 * np.pi * B.F1 * t + rng.uniform(0, 2 * np.pi))
            c2 = a * np.cos(2 * np.pi * f * B.F1 * t + phi)
            x = c1 + c2 + B.NOISE_SD * rng.standard_normal(B.N)
            rms = np.sqrt((c1[B.INTERIOR] ** 2).mean())
            modes = fit_modes(x, rng)
            best = min(modes, key=lambda z: z[0])[1]
            m, v = B.posterior_high(x, B.unpack(best))
            e = (m - c1)[B.INTERIOR]
            sd = np.sqrt(v[B.INTERIOR])
            res["plug_err"][i, j] = np.sqrt((e ** 2).mean()) / rms
            res["plug_sd"][i, j] = np.sqrt((sd ** 2).mean()) / rms
            res["plug_cover"][i, j] = float((np.abs(e) <= 1.96 * sd).mean())
            m, v, info = integrated_posterior(x, modes, rng_is)
            e = (m - c1)[B.INTERIOR]
            sd = np.sqrt(v[B.INTERIOR])
            res["int_err"][i, j] = np.sqrt((e ** 2).mean()) / rms
            res["int_sd"][i, j] = np.sqrt((sd ** 2).mean()) / rms
            res["int_cover"][i, j] = float((np.abs(e) <= 1.96 * sd).mean())
            res["ess"][i, j] = info["ess"]
            res["n_modes"][i, j] = info["n_modes"]
        print(f"row {i + 1}/{len(B.LOG_AMPS)} {time.time() - t0:.0f}s | " + " ".join(
            f"{k} {np.median(res[k][:i + 1], axis=0)[-3:].round(2)}" for k in ("plug_cover", "int_cover")), flush=True)
    np.savez(OUT / "exp_b_hyper.npz", ratios=B.RATIOS, log_amps=B.LOG_AMPS, **res)
    cyc = (1 - B.RATIOS) * B.F1 * B.N
    summ = {"cycles_per_window": cyc.round(3).tolist()}
    for k in keys:
        summ[k + "_median_by_ratio"] = np.median(res[k], axis=0).round(4).tolist()
    for k in ("plug_cover", "int_cover"):
        summ[k + "_mean_by_ratio"] = res[k].mean(axis=0).round(4).tolist()
    (OUT / "exp_b_hyper_summary.json").write_text(json.dumps(summ, indent=2))
    print(json.dumps(summ, indent=2))


if __name__ == "__main__":
    run()


def mcmc_posterior(x, modes, rng, nwalk=28, nstep=320, burn=160, nuse=120):
    """Ensemble MCMC over the 7 hyperparameters (flat prior on the optimizer box),
    walkers started around all local optima; tone posterior averaged over draws."""
    import emcee
    f = lambda p: B.nll(p, x)

    def logp(p):
        if np.any(p < BOUNDS[:, 0]) or np.any(p > BOUNDS[:, 1]):
            return -np.inf
        return -f(p)

    qs = [canonical(p) for _, p in sorted(modes, key=lambda z: z[0])]
    p0 = np.array([np.clip(qs[k % len(qs)] + 0.01 * rng.standard_normal(7), BOUNDS[:, 0] + 1e-6, BOUNDS[:, 1] - 1e-6)
                   for k in range(nwalk)])
    sampler = emcee.EnsembleSampler(nwalk, 7, logp, moves=[(emcee.moves.DEMove(), 0.8), (emcee.moves.DESnookerMove(), 0.2)])
    sampler.run_mcmc(p0, nstep, progress=False)
    chain = sampler.get_chain(discard=burn, flat=True)
    idx = rng.choice(len(chain), nuse, replace=False)
    means, vars_ = [], []
    for z in chain[idx]:
        m, v = B.posterior_high(x, B.unpack(z))
        means.append(m)
        vars_.append(v)
    means, vars_ = np.array(means), np.array(vars_)
    mean = means.mean(0)
    var = vars_.mean(0) + means.var(0)
    return mean, var, dict(acc=float(np.mean(sampler.acceptance_fraction)))
