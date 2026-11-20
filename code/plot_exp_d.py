"""Figure for the EEG experiments D1 and D2."""
import json
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT = Path(__file__).parent / "results"
fits = json.loads((OUT / "exp_d1_fits.json").read_text())
rows = json.loads((OUT / "exp_d1_rows.json").read_text())
ex = json.loads((OUT / "exp_d2_example.json").read_text())

fig, axes = plt.subplots(1, 4, figsize=(7.2, 2.3))
ax = axes[0]
for subj, c in [("S001", "#1b6ca8"), ("S009", "#d1495b")]:
    f = np.array(fits[subj]["freq"])
    ax.semilogy(f, fits[subj]["psd"], color=c, lw=0.8, alpha=0.6)
    ax.semilogy(f, fits[subj]["model"], color=c, lw=1.4, label=subj)
ax.set_xlim(1, 35)
ax.set_xlabel("frequency (Hz)")
ax.set_ylabel(r"PSD ($\mu$V$^2$/Hz)")
ax.set_title("(a) C3 spectrum and fit", fontsize=8)
ax.legend(fontsize=6.5, frameon=False)

ax = axes[1]
subs = sorted({r["subject"] for r in rows})
for i, s in enumerate(subs):
    r = [q for q in rows if q["subject"] == s]
    ax.scatter([q["mu_ambiguity_fraction"] for q in r], [q["mu_amp_relwidth"] for q in r],
               s=8, color=plt.cm.tab10(i), label=s[1:])
ax.set_xlabel(r"$\mu$ ambiguity fraction")
ax.set_ylabel("rel. width of amplitude band")
ax.set_title(r"(b) $\mu$ rhythm, 60 segments", fontsize=8)

t = np.array(ex["t"])
I = slice(40, len(t) - 40)
ax = axes[2]
aq = np.array(ex["amp_q"])
ax.fill_between(t[I], aq[0][I], aq[2][I], color="#1b6ca8", alpha=0.25, lw=0, label="GP 95% band")
ax.plot(t[I], aq[1][I], color="#1b6ca8", lw=1, label="GP median")
ax.plot(t[I], np.array(ex["hb_amp"])[I], "k:", lw=1, label="band-pass+Hilbert")
ax.plot(t[I], np.array(ex["a"])[I], "k", lw=1.3, label="true")
ax.set_xlabel("time (s)")
ax.set_ylabel(r"amplitude ($\mu$V)")
ax.set_title("(c) injected: amplitude", fontsize=8)

ax = axes[3]
fq = np.array(ex["if_q"])
ax.fill_between(t[I], fq[0][I], fq[2][I], color="#1b6ca8", alpha=0.25, lw=0)
ax.plot(t[I], fq[1][I], color="#1b6ca8", lw=1, label="GP median, 95% band")
ax.plot(t[I], np.array(ex["hb_if"])[I], "k:", lw=1, label="band-pass+Hilbert")
ax.plot(t[I], np.array(ex["f"])[I], "k", lw=1.3, label="true")
ax.legend(fontsize=5.5, frameon=False, loc="lower left")
ax.set_ylim(2, 8)
ax.set_xlabel("time (s)")
ax.set_ylabel("frequency (Hz)")
ax.set_title("(d) injected: frequency", fontsize=8)
fig.tight_layout()
fig.savefig(OUT / "fig_exp_d.pdf")
fig.savefig(OUT / "fig_exp_d.png", dpi=200)
