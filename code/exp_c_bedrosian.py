"""Experiment C: Bedrosian violation and the quadrature residual.

x(t) = a(t) cos(2 pi f0 t) + noise, with a random positive envelope a(t)
whose bandwidth B grows relative to the carrier f0. When B is small,
Bedrosian's condition holds and the analytic signal recovers a(t); as B/f0
grows it fails.

A single-component GP (spectral-mixture prior, hyperparameters by maximum
marginal likelihood) is completed with residual S_eps = kappa * S_X for
kappa in {0, 0.25, 1}. We report, on the window interior, the relative error
of the posterior median instantaneous amplitude and the coverage of the true
a(t) by the 95% credible band, together with the error of the Hilbert
amplitude |x + i H x|. Corollary 1 predicts that with kappa = 0 the bands
only reflect sampling noise and lose coverage as the condition fails.
"""
import json
import sys
from pathlib import Path

import numpy as np
from scipy.linalg import toeplitz, cho_factor, cho_solve
from scipy.optimize import minimize
from scipy.signal import hilbert
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).parent))
from cgp_core import gauss_bump, DependentCGP, posterior_amplitude_samples

OUT = Path(__file__).parent / "results"
N, F0, NOISE_SD, R = 400, 0.05, 0.05, 20
INTERIOR = slice(60, N - 60)
BRATIOS = np.array([0.05, 0.1, 0.2, 0.35, 0.5, 0.75, 1.0])
KAPPAS = [0.0, 0.02, 0.05, 0.25]
TAU = np.arange(N)


def envelope(B, rng):
    """Positive random envelope with Gaussian-shaped spectrum of width B."""
    f = np.fft.rfftfreq(4 * N)
    amp = np.exp(-0.5 * (f / B) ** 2)
    z = np.fft.irfft(amp * (rng.standard_normal(len(f)) + 1j * rng.standard_normal(len(f))))
    z = z[:N] / z[:N].std()
    return np.exp(0.35 * z)


def nll(p, x):
    mu, sd, var, noise = 0.5 / (1 + np.exp(-p[0])), np.exp(p[1]), np.exp(p[2]), np.exp(p[3])
    k = var * np.exp(-2 * np.pi ** 2 * sd ** 2 * TAU ** 2) * np.cos(2 * np.pi * mu * TAU)
    K = toeplitz(k) + (noise + 1e-8) * np.eye(N)
    try:
        cf = cho_factor(K, lower=True)
    except np.linalg.LinAlgError:
        return 1e10
    return 0.5 * x @ cho_solve(cf, x) + np.log(np.diag(cf[0])).sum()


def fit(x):
    best = None
    for sd0 in [0.002, 0.01, 0.03]:
        p0 = np.array([np.log(F0 / (0.5 - F0)), np.log(sd0), np.log(x.var()), np.log(1e-3)])
        r = minimize(nll, p0, args=(x,), method="L-BFGS-B",
                     bounds=[(-6, 0), (np.log(5e-4), np.log(0.1)), (-6, 4), (np.log(1e-6), 0)])
        if best is None or r.fun < best.fun:
            best = r
    p = best.x
    return 0.5 / (1 + np.exp(-p[0])), np.exp(p[1]), np.exp(p[2]), np.exp(p[3])


def run():
    rng = np.random.default_rng(11)
    t = np.arange(N)
    out = {"hilbert_err": np.zeros((len(BRATIOS), R))}
    for k in KAPPAS:
        out[f"gp_err_k{k}"] = np.zeros((len(BRATIOS), R))
        out[f"gp_cover_k{k}"] = np.zeros((len(BRATIOS), R))
        out[f"gp_width_k{k}"] = np.zeros((len(BRATIOS), R))
    example = None
    for i, br in enumerate(BRATIOS):
        for r in range(R):
            a = envelope(br * F0, rng)
            x = a * np.cos(2 * np.pi * F0 * t + rng.uniform(0, 2 * np.pi))
            x = x + NOISE_SD * rng.standard_normal(N)
            I = INTERIOR
            arms = np.sqrt((a[I] ** 2).mean())
            ha = np.abs(hilbert(x))
            out["hilbert_err"][i, r] = np.sqrt(((ha - a)[I] ** 2).mean()) / arms
            mu, sd, var, noise = fit(x)
            s = gauss_bump(mu, sd, var)
            for k in KAPPAS:
                model = DependentCGP(np.array([[s]]), noise, resid=[k * s]).fit(x)
                mean, cov = model.component(0)
                A = posterior_amplitude_samples(mean, cov, 300, rng)
                lo, med, hi = np.percentile(A, [2.5, 50, 97.5], axis=1)
                out[f"gp_err_k{k}"][i, r] = np.sqrt(((med - a)[I] ** 2).mean()) / arms
                out[f"gp_cover_k{k}"][i, r] = ((a[I] >= lo[I]) & (a[I] <= hi[I])).mean()
                out[f"gp_width_k{k}"][i, r] = (hi - lo)[I].mean() / arms
                if r == 0 and br == 0.75:
                    example = example or {}
                    example[k] = (lo, med, hi)
            if r == 0 and br == 0.75:
                example["truth"] = (a, x, ha)
        print(f"B/f0={br} done", flush=True)
    np.savez(OUT / "exp_c_results.npz", bratios=BRATIOS, **out)
    summary = {}
    for i, br in enumerate(BRATIOS):
        row = {"hilbert_err": float(np.median(out["hilbert_err"][i]))}
        for k in KAPPAS:
            row[f"gp_err_k{k}"] = float(np.median(out[f"gp_err_k{k}"][i]))
            row[f"gp_cover_k{k}"] = float(np.mean(out[f"gp_cover_k{k}"][i]))
            row[f"gp_width_k{k}"] = float(np.median(out[f"gp_width_k{k}"][i]))
        summary[f"B/f0={br}"] = row
    (OUT / "exp_c_summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))

    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.6))
    ax = axes[0]
    ax.plot(BRATIOS, np.median(out["hilbert_err"], 1), "k-o", ms=3, label="Hilbert")
    cols = {0.0: "#1b6ca8", 0.02: "#e09f3e", 0.05: "#d1495b", 0.25: "#2e8b57"}
    for k in KAPPAS:
        ax.plot(BRATIOS, np.median(out[f"gp_err_k{k}"], 1), "-o", ms=3, color=cols[k],
                label=rf"GP, $\kappa={k}$")
    ax.set_xlabel(r"envelope bandwidth $B/f_0$")
    ax.set_ylabel("relative amplitude error")
    ax.set_title("(a) error", fontsize=9)
    ax.legend(fontsize=6.5, frameon=False)
    ax = axes[1]
    for k in KAPPAS:
        ax.plot(BRATIOS, np.mean(out[f"gp_cover_k{k}"], 1), "-o", ms=3, color=cols[k],
                label=rf"$\kappa={k}$")
    ax.axhline(0.95, color="0.5", lw=0.8, ls=":")
    ax.set_ylim(0, 1.02)
    ax.set_xlabel(r"envelope bandwidth $B/f_0$")
    ax.set_ylabel("coverage of 95% band")
    ax.set_title("(b) coverage", fontsize=9)
    ax.legend(fontsize=6.5, frameon=False)
    ax = axes[2]
    a, x, ha = example["truth"]
    tt = np.arange(N)
    ax.plot(tt, a, "k", lw=1.2, label="true $a(t)$")
    ax.plot(tt, ha, "k:", lw=1, label="Hilbert")
    for k, c in [(0.25, cols[0.25]), (0.0, cols[0.0])]:
        lo, med, hi = example[k]
        ax.fill_between(tt, lo, hi, color=c, alpha=0.35 if k == 0.0 else 0.18, lw=0, label=rf"95% band, $\kappa={k}$")
    ax.set_xlim(150, 260)
    ax.set_ylim(0, None)
    ax.set_xlabel("time (samples)")
    ax.set_title(r"(c) example, $B/f_0=0.75$", fontsize=9)
    ax.legend(fontsize=5.5, frameon=False, loc="upper left", ncol=2)
    fig.tight_layout()
    fig.savefig(OUT / "fig_exp_c.pdf")
    fig.savefig(OUT / "fig_exp_c.png", dpi=200)


if __name__ == "__main__":
    run()
