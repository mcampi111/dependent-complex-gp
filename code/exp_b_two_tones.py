"""Experiment B: one or two components? Two tones, after Rilling and Flandrin (2008).

x(t) = cos(2 pi f1 t) + a cos(2 pi f f1 t + phi) + noise, over a grid of
frequency ratios f in (0, 1) and amplitude ratios a.
  * EMD: first IMF taken as the estimate of the high-frequency tone.
  * NLS: joint least-squares fit of two sinusoids with unknown frequencies
    (variable projection: grid search over the frequency pair, then local
    refinement), the correctly specified parametric model; 95% bands for the
    high-frequency tone by the delta method.
  * GP: two spectral-mixture components with all hyperparameters (centres,
    widths, powers, noise) fitted by maximum marginal likelihood from
    several initialisations, independence prior. The posterior mean of the
    higher-centre component estimates the high-frequency tone; the posterior
    standard deviation measures decomposition ambiguity.
Metrics on the interior of the window: relative error of the estimate,
posterior sd relative to the tone rms, and coverage of the 95% band.
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
from scipy.linalg import cho_factor, cho_solve, toeplitz
from scipy.optimize import minimize
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PyEMD import EMD

OUT = Path(__file__).parent / "results"
OUT.mkdir(exist_ok=True)

N = 400
F1 = 0.08
NOISE_SD = 0.02
INTERIOR = slice(50, N - 50)
TAU = np.arange(N)
FINE = len(sys.argv) > 1 and sys.argv[1] == "fine"
RATIOS = (np.array([0.80, 0.85, 0.90, 0.93, 0.95, 0.96, 0.97, 0.98, 0.99, 0.995]) if FINE
          else np.round(np.linspace(0.15, 0.95, 17), 3))
TAG = "_fine" if FINE else ""
LOG_AMPS = np.round(np.linspace(-1.0, 1.0, 9), 3)


def sm_kernel(mu, sd, var):
    env = var * np.exp(-2 * np.pi ** 2 * sd ** 2 * TAU ** 2)
    return env * np.cos(2 * np.pi * mu * TAU), env * np.sin(2 * np.pi * mu * TAU)


def unpack(p):
    mu = 0.5 / (1 + np.exp(-p[0:2]))          # centres in (0, 0.5)
    sd = np.exp(p[2:4])
    var = np.exp(p[4:6])
    noise = np.exp(p[6])
    return mu, sd, var, noise


def nll(p, x):
    mu, sd, var, noise = unpack(p)
    k = sm_kernel(mu[0], sd[0], var[0])[0] + sm_kernel(mu[1], sd[1], var[1])[0]
    K = toeplitz(k) + (noise + 1e-8) * np.eye(N)
    try:
        cf = cho_factor(K, lower=True)
    except np.linalg.LinAlgError:
        return 1e10
    a = cho_solve(cf, x)
    return 0.5 * x @ a + np.log(np.diag(cf[0])).sum()


def fit_gp(x, rng, n_init=8):
    """Maximum marginal likelihood from periodogram-based and random starts."""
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
    best = None
    for m0 in starts:
        p0 = np.concatenate([logit(m0), np.log([0.002, 0.002]), np.log([0.3, 0.3]),
                             [np.log(1e-3)]])
        r = minimize(nll, p0, args=(x,), method="L-BFGS-B",
                     bounds=[(-8, 8)] * 2 + [(np.log(5e-4), np.log(0.05))] * 2
                     + [(np.log(1e-4), np.log(50))] * 2 + [(np.log(1e-6), np.log(1))],
                     options={"maxiter": 300})
        if best is None or r.fun < best.fun:
            best = r
    return unpack(best.x)


def posterior_high(x, params):
    mu, sd, var, noise = params
    hi = int(np.argmax(mu))
    k = [sm_kernel(mu[j], sd[j], var[j])[0] for j in range(2)]
    K = toeplitz(k[0] + k[1]) + noise * np.eye(N)
    cf = cho_factor(K, lower=True)
    C = toeplitz(k[hi])
    mean = C @ cho_solve(cf, x)
    var_post = np.diag(C - C @ cho_solve(cf, C))
    return mean, np.clip(var_post, 0, None)


GRID = np.arange(0.002, 0.2, 0.5 / N)


def _design(fa, fb, t):
    return np.column_stack([np.cos(2 * np.pi * fa * t), np.sin(2 * np.pi * fa * t),
                            np.cos(2 * np.pi * fb * t), np.sin(2 * np.pi * fb * t)])


def _rss(fr, x, t):
    A = _design(fr[0], fr[1], t)
    c, *_ = np.linalg.lstsq(A, x, rcond=None)
    r = x - A @ c
    return r @ r


def fit_nls(x):
    """Two sinusoids with unknown frequencies; returns the high tone and its delta-method sd."""
    t = np.arange(N)
    C = np.cos(2 * np.pi * GRID[:, None] * t[None])
    S = np.sin(2 * np.pi * GRID[:, None] * t[None])
    best = []
    for i in range(len(GRID)):
        for j in range(i + 1, len(GRID)):
            A = np.column_stack([C[i], S[i], C[j], S[j]])
            G = A.T @ A
            try:
                c = np.linalg.solve(G, A.T @ x)
            except np.linalg.LinAlgError:
                continue
            best.append((x @ x - c @ (A.T @ x), GRID[i], GRID[j]))
    best.sort()
    # refine the best pairs and add starts that split the main peak (close tones)
    P = np.abs(np.fft.rfft(x * np.hanning(N), n=8 * N)) ** 2
    fp = np.fft.rfftfreq(8 * N)[np.argmax(P)]
    starts = [(b[1], b[2]) for b in best[:5]] + [(fp - d / N, fp + d / N) for d in (0.1, 0.25, 0.5)]
    sol = None
    for st in starts:
        r = minimize(_rss, np.array(st), args=(x, t), method="Nelder-Mead",
                     options={"xatol": 1e-7, "fatol": 1e-10, "maxiter": 2000})
        if sol is None or r.fun < sol.fun:
            sol = r
    fa, fb = sorted(sol.x)
    A = _design(fa, fb, t)
    c, *_ = np.linalg.lstsq(A, x, rcond=None)
    resid = x - A @ c
    s2 = resid @ resid / (N - 6)
    # Jacobian of the full model in (fa, fb, c1..c4); high tone = columns 2, 3 at fb
    da = 2 * np.pi * t * (-c[0] * np.sin(2 * np.pi * fa * t) + c[1] * np.cos(2 * np.pi * fa * t))
    db = 2 * np.pi * t * (-c[2] * np.sin(2 * np.pi * fb * t) + c[3] * np.cos(2 * np.pi * fb * t))
    J = np.column_stack([da, db, A])
    cov = s2 * np.linalg.pinv(J.T @ J)
    high = A[:, 2:] @ c[2:]
    g = np.column_stack([np.zeros(N), db, np.zeros((N, 2)), A[:, 2:]])
    var = np.einsum("ij,jk,ik->i", g, cov, g)
    return high, np.sqrt(np.clip(var, 0, None)), (fa, fb)


def run():
    rng = np.random.default_rng(7)
    t = np.arange(N)
    res = {k: np.zeros((len(LOG_AMPS), len(RATIOS))) for k in
           ["emd_err", "gp_err", "gp_sd", "gp_cover", "nls_err", "nls_sd", "nls_cover"]}
    t0 = time.time()
    for i, la in enumerate(LOG_AMPS):
        a = 10 ** la
        for j, f in enumerate(RATIOS):
            phi = rng.uniform(0, 2 * np.pi)
            c1 = np.cos(2 * np.pi * F1 * t + rng.uniform(0, 2 * np.pi))
            c2 = a * np.cos(2 * np.pi * f * F1 * t + phi)
            x = c1 + c2 + NOISE_SD * rng.standard_normal(N)
            rms = np.sqrt((c1[INTERIOR] ** 2).mean())
            imfs = EMD().emd(x)
            est = imfs[0] if imfs.ndim > 1 else imfs
            res["emd_err"][i, j] = np.sqrt(((est - c1)[INTERIOR] ** 2).mean()) / rms
            params = fit_gp(x, rng)
            mean, v = posterior_high(x, params)
            e = (mean - c1)[INTERIOR]
            sd = np.sqrt(v[INTERIOR])
            res["gp_err"][i, j] = np.sqrt((e ** 2).mean()) / rms
            res["gp_sd"][i, j] = np.sqrt((sd ** 2).mean()) / rms
            res["gp_cover"][i, j] = float((np.abs(e) <= 1.96 * sd).mean())
            high, hsd, _ = fit_nls(x)
            e = (high - c1)[INTERIOR]
            res["nls_err"][i, j] = np.sqrt((e ** 2).mean()) / rms
            res["nls_sd"][i, j] = np.sqrt((hsd[INTERIOR] ** 2).mean()) / rms
            res["nls_cover"][i, j] = float((np.abs(e) <= 1.96 * hsd[INTERIOR]).mean())
        print(f"row {i + 1}/{len(LOG_AMPS)} done, {time.time() - t0:.0f}s", flush=True)
    np.savez(OUT / f"exp_b_results{TAG}.npz", ratios=RATIOS, log_amps=LOG_AMPS, **res)

    summary = {}
    for name, sel in [("f<=0.5", RATIOS <= 0.5), ("0.5<f<0.8", (RATIOS > 0.5) & (RATIOS < 0.8)),
                      ("f>=0.8", RATIOS >= 0.8)]:
        summary[name] = {k: float(np.median(v[:, sel])) for k, v in res.items()}
    summary["all"] = {k: float(np.median(v)) for k, v in res.items()}
    good = res["gp_err"] < 0.2
    summary["coverage_where_gp_err<0.2"] = float(res["gp_cover"][good].mean()) if good.any() else None
    summary["corr_gp_sd_vs_gp_err"] = float(np.corrcoef(np.log(res["gp_sd"].ravel() + 1e-6),
                                                        np.log(res["gp_err"].ravel() + 1e-6))[0, 1])
    (OUT / f"exp_b_summary{TAG}.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))

    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.5), sharey=True)
    ext = [RATIOS[0], RATIOS[-1], LOG_AMPS[0], LOG_AMPS[-1]]
    panels = [("emd_err", "(a) EMD error"), ("gp_err", "(b) GP error"),
              ("gp_sd", "(c) GP posterior sd")]
    for ax, (key, title) in zip(axes, panels):
        im = ax.imshow(np.log10(np.clip(res[key], 1e-3, None)), origin="lower", aspect="auto",
                       extent=ext, cmap="viridis", vmin=-3, vmax=0.3)
        ax.contour(RATIOS, LOG_AMPS, res["emd_err"], levels=[0.3], colors="w",
                   linewidths=1, linestyles="--")
        ax.set_title(title, fontsize=9)
        ax.set_xlabel("frequency ratio $f$")
    axes[0].set_ylabel(r"$\log_{10}$ amplitude ratio $a$")
    cb = fig.colorbar(im, ax=axes, fraction=0.025)
    cb.set_label(r"$\log_{10}$ (relative to tone rms)", fontsize=8)
    fig.savefig(OUT / f"fig_exp_b{TAG}.pdf", bbox_inches="tight")
    fig.savefig(OUT / f"fig_exp_b{TAG}.png", dpi=200, bbox_inches="tight")


if __name__ == "__main__":
    run()
