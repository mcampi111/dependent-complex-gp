"""Experiment A: decomposition ambiguity, theory vs simulation.

Two overlapping narrowband components with constant coherence gamma.
For each gamma we draw R realisations, observe the noisy sum, compute the
posterior mean of component 1 under the correct prior, and compare:
  (i) the spectrum of the posterior error with the theoretical density D11(w)
      of Proposition 4 / Corollary 2;
  (ii) the posterior variance reported by the model with the empirical MSE.
A misspecified independence prior is fitted to coherent data for contrast.
"""
import json
import sys
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).parent))
from cgp_core import (FREQ, DW, gauss_bump, cross_spectrum, DependentCGP,
                      sample_components, theory_D11)

OUT = Path(__file__).parent / "results"
OUT.mkdir(exist_ok=True)

N, R, NOISE, THETA = 256, 400, 0.01, 0.7
INTERIOR = slice(48, N - 48)
s1 = gauss_bump(0.10, 0.015, 1.0)
s2 = gauss_bump(0.13, 0.015, 1.0)


def spec_matrix(gamma, theta=THETA):
    c = cross_spectrum(s1, s2, gamma, theta)
    return np.array([[s1, c], [np.conj(c), s2]])


def posterior_x1(model_S, data):
    model = DependentCGP(model_S, NOISE).fit(data[:, 0])
    from scipy.linalg import cho_solve
    C = model.blocks[(0, 0)][0] + model.blocks[(0, 1)][0]
    mean = C @ cho_solve(model.cf, data)
    _, cov = model.component(0)
    var = np.diag(cov)[:N]
    return mean, var


def error_spectrum(err):
    """Hann-windowed periodogram averaged over draws, on the FFT grid."""
    w = np.hanning(N)
    w = w / np.sqrt((w ** 2).mean())
    P = np.abs(np.fft.fft(err * w[:, None], axis=0)) ** 2 / N
    f = np.fft.fftfreq(N)
    order = np.argsort(f)
    return f[order], P.mean(axis=1)[order]


def run():
    rng = np.random.default_rng(20261120)
    summary = {}
    curves = {}
    for gamma in [0.0, 0.6, 0.95]:
        S = spec_matrix(gamma)
        comps = sample_components(S, N, rng, R)
        x = comps[0] + comps[1] + np.sqrt(NOISE) * rng.standard_normal((N, R))
        mean, var = posterior_x1(S, x)
        err = comps[0] - mean
        f, P = error_spectrum(err)
        curves[gamma] = (f, P, theory_D11(S, NOISE))
        mse = float((err[INTERIOR] ** 2).mean())
        pv = float(var[INTERIOR].mean())
        summary[f"gamma={gamma}"] = {
            "empirical_mse_interior": mse,
            "posterior_var_interior": pv,
            "theory_integrated_D11": float(theory_D11(S, NOISE).sum() * DW),
            "prior_var_x1": 1.0,
        }
        if gamma == 0.95:
            mean_mis, var_mis = posterior_x1(spec_matrix(0.0), x)
            err_mis = comps[0] - mean_mis
            summary["misspecified_indep_prior_on_gamma=0.95_data"] = {
                "empirical_mse_interior": float((err_mis[INTERIOR] ** 2).mean()),
                "posterior_var_interior": float(var_mis[INTERIOR].mean()),
            }
    # anti-phase coupling: the components cancel in the sum, and dependence
    # increases the ambiguity above its value under independence
    rng2 = np.random.default_rng(20261121)
    S = spec_matrix(0.6, np.pi)
    comps = sample_components(S, N, rng2, R)
    x = comps[0] + comps[1] + np.sqrt(NOISE) * rng2.standard_normal((N, R))
    mean, var = posterior_x1(S, x)
    err = comps[0] - mean
    summary["gamma=0.6,theta=pi"] = {
        "empirical_mse_interior": float((err[INTERIOR] ** 2).mean()),
        "posterior_var_interior": float(var[INTERIOR].mean()),
        "theory_integrated_D11": float(theory_D11(S, NOISE).sum() * DW),
        "prior_var_x1": 1.0,
    }
    (OUT / "exp_a_summary.json").write_text(json.dumps(summary, indent=2))

    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.6))
    pos = FREQ > 0
    ax = axes[0]
    ax.plot(FREQ[pos], s1[pos], color="0.6", lw=1, label=r"$S_{11}$")
    ax.plot(FREQ[pos], s2[pos], color="0.6", lw=1, ls="--", label=r"$S_{22}$")
    ax.set_xlim(0.03, 0.2)
    ax.set_xlabel("frequency (cycles/sample)")
    ax.set_ylabel("spectral density")
    ax.set_title("(a) component spectra", fontsize=9)
    ax.legend(fontsize=7, frameon=False)
    ax = axes[1]
    colors = {0.0: "#1b6ca8", 0.6: "#d1495b", 0.95: "#2e8b57"}
    for gamma, (f, P, D) in curves.items():
        ax.plot(FREQ[pos], D[pos], color=colors[gamma], lw=1.5,
                label=rf"theory, $\gamma={gamma}$")
        sel = f > 0
        ax.plot(f[sel], P[sel], "o", ms=2.5, color=colors[gamma], alpha=0.8)
    ax.set_xlim(0.03, 0.2)
    ax.set_xlabel("frequency (cycles/sample)")
    ax.set_ylabel(r"$D_{11}(\omega)$")
    ax.set_title("(b) posterior error spectrum (dots) vs theory", fontsize=9)
    ax.legend(fontsize=7, frameon=False)
    fig.tight_layout()
    fig.savefig(OUT / "fig_exp_a.pdf")
    fig.savefig(OUT / "fig_exp_a.png", dpi=200)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    run()
