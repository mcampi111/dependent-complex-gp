"""Figure for the fine two-tone grid: behaviour near the Fourier resolution limit."""
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT = Path(__file__).parent / "results"
d = np.load(OUT / "exp_b_results_fine.npz")
N, F1 = 400, 0.08
cycles = (1 - d["ratios"]) * F1 * N  # frequency spacing times window length

fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.5))
ax = axes[0]
for key, lab, c in [("emd_err", "EMD error", "0.4"), ("gp_err", "GP error", "#1b6ca8"),
                    ("gp_sd", "GP posterior sd", "#d1495b")]:
    q = np.percentile(d[key], [25, 50, 75], axis=0)
    ax.plot(cycles, q[1], "-o", ms=3, color=c, label=lab)
    ax.fill_between(cycles, q[0], q[2], color=c, alpha=0.15, lw=0)
ax.set_xscale("log")
ax.set_yscale("log")
ax.axvline(1.0, color="0.6", ls=":", lw=0.8)
ax.set_xlabel(r"spacing $\Delta f \cdot N$ (cycles per window)")
ax.set_ylabel("relative to tone rms")
ax.set_title("(a) error and posterior sd", fontsize=9)
ax.legend(fontsize=7, frameon=False)
ax = axes[1]
ax.plot(cycles, d["gp_cover"].mean(0), "-o", ms=3, color="#2e8b57")
ax.axhline(0.95, color="0.5", ls=":", lw=0.8)
ax.axvline(1.0, color="0.6", ls=":", lw=0.8)
ax.set_xscale("log")
ax.set_ylim(0, 1.05)
ax.set_xlabel(r"spacing $\Delta f \cdot N$ (cycles per window)")
ax.set_ylabel("coverage of 95% band")
ax.set_title("(b) coverage", fontsize=9)
for a_ in axes:
    a_.set_xticks([0.2, 0.5, 1, 2, 5])
    a_.set_xticklabels(["0.2", "0.5", "1", "2", "5"])
    a_.minorticks_off()
fig.tight_layout()
fig.savefig(OUT / "fig_exp_b_fine.pdf")
fig.savefig(OUT / "fig_exp_b_fine.png", dpi=200)
