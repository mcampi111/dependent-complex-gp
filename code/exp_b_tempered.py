"""Experiment B below one cycle per window: hyperparameters by tempered MCMC.

Near the Fourier resolution limit the marginal likelihood of the two-component GP
has several local optima, and the plug-in posterior loses coverage. Here the
hyperparameters are sampled by parallel-tempering Metropolis (flat prior on the
optimizer box, 8 temperatures, adaptive random-walk proposals, swaps between
adjacent temperatures, chains started at all local optima), and the posterior of
the high-frequency tone is averaged over the draws of the cold chain. Signals are
those of the fine grid of exp_b_two_tones (same random stream); only the three
ratios below one cycle per window (f = 0.98, 0.99, 0.995) are sampled.
Usage: python exp_b_tempered.py <part> with part in {0, 1} (amplitude rows split).
"""
import json
import sys
import time
from pathlib import Path

import numpy as np

part = int(sys.argv[1]) if len(sys.argv) > 1 else -1
sys.argv = [sys.argv[0], "fine"]
sys.path.insert(0, str(Path(__file__).parent))
import exp_b_two_tones as B
from exp_b_hyper import fit_modes, canonical, BOUNDS

OUT = Path(__file__).parent / "results"
HARD = {0.98, 0.99, 0.995}
BETAS = 0.35 ** np.arange(8)          # 1 down to about 6e-4
NITER, BURN, NUSE = 3000, 1500, 150


def pt_sample(x, modes, rng):
    f = lambda p: B.nll(p, x)
    K, d = len(BETAS), 7
    qs = [canonical(p) for _, p in sorted(modes, key=lambda z: z[0])]
    cur = np.array([qs[k % len(qs)] for k in range(K)])
    E = np.array([f(c) for c in cur])
    step = [np.diag((0.02 * (BOUNDS[:, 1] - BOUNDS[:, 0])) ** 2) / b ** 0.5 for b in BETAS]
    hist = [[] for _ in range(K)]
    cold, acc = [], np.zeros(K)
    for it in range(NITER):
        for k in range(K):
            prop = rng.multivariate_normal(cur[k], step[k])
            if np.all(prop >= BOUNDS[:, 0]) and np.all(prop <= BOUNDS[:, 1]):
                Ep = f(prop)
                if np.log(rng.uniform()) < -BETAS[k] * (Ep - E[k]):
                    cur[k], E[k] = prop, Ep
                    acc[k] += 1
            hist[k].append(cur[k].copy())
            if it > 200 and it % 100 == 0 and it < BURN:      # adapt during burn-in only
                H = np.array(hist[k][-500:])
                step[k] = 2.38 ** 2 / d * np.cov(H.T) + 1e-6 * np.eye(d)
        k = rng.integers(K - 1)
        if np.log(rng.uniform()) < (BETAS[k] - BETAS[k + 1]) * (E[k] - E[k + 1]):
            cur[[k, k + 1]] = cur[[k + 1, k]]
            E[[k, k + 1]] = E[[k + 1, k]]
        if it >= BURN:
            cold.append(cur[0].copy())
    cold = np.array(cold)
    idx = rng.choice(len(cold), NUSE, replace=False)
    means, vars_ = [], []
    for z in cold[idx]:
        m, v = B.posterior_high(x, B.unpack(z))
        means.append(m)
        vars_.append(v)
    means, vars_ = np.array(means), np.array(vars_)
    return means.mean(0), vars_.mean(0) + means.var(0), float(acc[0] / NITER)


def run():
    rng = np.random.default_rng(7)
    rng_pt = np.random.default_rng(1000 + max(part, 0))
    t = np.arange(B.N)
    rows = []
    t0 = time.time()
    for i, la in enumerate(B.LOG_AMPS):
        a = 10 ** la
        for j, fr in enumerate(B.RATIOS):
            phi = rng.uniform(0, 2 * np.pi)
            c1 = np.cos(2 * np.pi * B.F1 * t + rng.uniform(0, 2 * np.pi))
            c2 = a * np.cos(2 * np.pi * fr * B.F1 * t + phi)
            x = c1 + c2 + B.NOISE_SD * rng.standard_normal(B.N)
            modes = fit_modes(x, rng)                       # keeps the random stream aligned
            if float(fr) not in HARD or (part >= 0 and i % 2 != part):
                continue
            rms = np.sqrt((c1[B.INTERIOR] ** 2).mean())
            best = min(modes, key=lambda z: z[0])[1]
            m, v = B.posterior_high(x, B.unpack(best))
            e, sd = (m - c1)[B.INTERIOR], np.sqrt(v[B.INTERIOR])
            row = dict(log_amp=float(la), ratio=float(fr),
                       plug_err=float(np.sqrt((e ** 2).mean()) / rms),
                       plug_cover=float((np.abs(e) <= 1.96 * sd).mean()))
            m, v, acc = pt_sample(x, modes, rng_pt)
            e, sd = (m - c1)[B.INTERIOR], np.sqrt(v[B.INTERIOR])
            row.update(pt_err=float(np.sqrt((e ** 2).mean()) / rms), pt_sd=float(np.sqrt((sd ** 2).mean()) / rms),
                       pt_cover=float((np.abs(e) <= 1.96 * sd).mean()), acc_cold=acc)
            rows.append(row)
            print(f"{time.time() - t0:.0f}s", {k: round(v, 3) for k, v in row.items()}, flush=True)
    json.dump(rows, open(OUT / f"exp_b_tempered_part{part}.json", "w"), indent=1)


if __name__ == "__main__":
    run()
