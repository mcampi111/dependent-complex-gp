"""Figure for the two-channel EEG experiments E1, E2 and E3."""
import json
import sys
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.signal import coherence

sys.path.insert(0, str(Path(__file__).parent))
from eeg_common import FS, SEG
from eeg_twochannel import TwoChannelModel, load_pair

OUT = Path(__file__).parent / "results"
SUBJ = "S004"
rows1 = json.loads((OUT / "exp_e1_rows.json").read_text())
ex = json.loads((OUT / "exp_e2_example.json").read_text())
e3 = json.loads((OUT / "exp_e3_summary.json").read_text())["per_subject"]

fig, axes = plt.subplots(1, 4, figsize=(7.2, 2.3))

# (a) coherence between C3 and O, mean over the ten subjects: held-out data
# (21-61 s) against the model fitted on 1-21 s, and the Laplacian for contrast
ax = axes[0]
ff = np.linspace(0.5, 35, 600)
CR, CL, CM = [], [], []
for s_ in [f"S{i:03d}" for i in range(1, 11)]:
    xc, xo, _ = load_pair(s_, "R02")
    xl, _, _ = load_pair(s_, "R02", c3="laplacian")
    tr = slice(int(1 * FS), int(21 * FS))
    m = TwoChannelModel().fit_whittle(xc[tr], xo[tr], rng=np.random.default_rng(0))
    f, c_raw = coherence(xc[int(21 * FS):], xo[int(21 * FS):], fs=FS, nperseg=SEG)
    _, c_lap = coherence(xl[int(21 * FS):], xo[int(21 * FS):], fs=FS, nperseg=SEG)
    S = m.spectral_matrix(ff, m.th)
    CR.append(c_raw); CL.append(c_lap)
    CM.append(np.abs(S[:, 0, 1]) ** 2 / (S[:, 0, 0].real * S[:, 1, 1].real))
sel = (f > 0.5) & (f < 35)
ax.plot(f[sel], np.mean(CR, 0)[sel], color="#1b6ca8", lw=0.8, alpha=0.7, label="C3, held-out data")
ax.plot(ff, np.mean(CM, 0), color="#1b6ca8", lw=1.6, label="C3, model")
ax.plot(f[sel], np.mean(CL, 0)[sel], color="0.4", lw=0.8, ls="--", label="Laplacian, data")
ax.set_xlim(1, 35)
ax.set_ylim(0, 1)
ax.set_xlabel("frequency (Hz)")
ax.set_ylabel(r"coherence with O")
ax.set_title("(a) coherence, mean of 10", fontsize=8)
ax.legend(fontsize=5.5, frameon=False, loc="upper right")

# (b) held-out prediction of C3
ax = axes[1]
a1 = np.array([r["single_rmse_rel"] for r in rows1])
a2 = np.array([r["two_rmse_rel"] for r in rows1])
subs = sorted({r["subject"] for r in rows1})
for i, s in enumerate(subs):
    idx = [j for j, r in enumerate(rows1) if r["subject"] == s]
    ax.scatter(a1[idx], a2[idx], s=7, color=plt.cm.tab10(i))
lo, hi = 0.3, 1.5
ax.plot([lo, hi], [lo, hi], "k", lw=0.7)
ax.set_xlim(lo, hi)
ax.set_ylim(lo, hi)
ax.set_xlabel("rel. RMSE, C3 only")
ax.set_ylabel("rel. RMSE, C3 and O")
ax.set_title("(b) held-out C3, 100 segments", fontsize=8)

# (c) injected oscillation under real alpha leakage
ax = axes[2]
t = np.array(ex["t"])
two, single = np.array(ex["two"]), np.array(ex["single"])
ax.fill_between(t, two[0], two[2], color="#1b6ca8", alpha=0.25, lw=0, label="two channels, 95%")
ax.plot(t, two[1], color="#1b6ca8", lw=1)
ax.fill_between(t, single[0], single[2], color="#d1495b", alpha=0.2, lw=0, label="one channel, 95%")
ax.plot(t, single[1], color="#d1495b", lw=1)
ax.plot(t, ex["bp"], "k:", lw=1, label="band-pass+Hilbert")
ax.plot(t, ex["reg"], color="0.5", lw=0.8, ls="--", label="regression on O")
ax.plot(t, ex["a"], "k", lw=1.3, label="true")
ax.set_xlabel("time (s)")
ax.set_ylabel(r"amplitude ($\mu$V)")
ax.set_title(f"(c) injected, leak 4:1, {SUBJ}", fontsize=8)
top = max(np.max(single[2]), np.max(ex["bp"]), np.max(two[2]))
ax.set_ylim(0, 1.55 * top)
ax.legend(fontsize=4.8, frameon=False, loc="upper center", ncol=2, columnspacing=0.8, handlelength=1.6)

# (d) movement-related desynchronization
ax = axes[3]
subs = sorted(e3)
x = np.arange(len(subs))
for k, (name, col, dx, lab) in enumerate([("two", "#1b6ca8", -0.15, "GP, C3 and O"),
                                         ("twoC3only", "#d1495b", 0.15, "GP, C3 only")]):
    est = np.array([e3[s][name]["ERD"]["est"] for s in subs])
    ci = np.array([e3[s][name]["ERD"]["ci"] for s in subs])
    ci = np.clip(ci, -1.0, 1.1)
    ax.errorbar(x + dx, 100 * est, yerr=100 * np.abs(ci.T - est), fmt="o", ms=2.5, lw=0.8,
                color=col, label=lab, capsize=0)
ax.scatter(x, [100 * e3[s]["lap"]["ERD"]["est"] for s in subs], marker="x", s=12, color="k",
           label="Laplacian", zorder=3)
ax.scatter(x, [100 * e3[s]["bp"]["ERD"]["est"] for s in subs], marker="_", s=30, color="0.4",
           label="band-pass, C3", zorder=3)
ax.axhline(0, color="k", lw=0.5)
ax.set_ylim(-105, 160)
ax.set_xticks(x)
ax.set_xticklabels([str(int(s[1:])) for s in subs], fontsize=5.5)
ax.set_xlabel("subject")
ax.set_ylabel(r"ERD (% power change)")
ax.set_title("(d) right fist against rest", fontsize=8)
ax.legend(fontsize=4.8, frameon=False, loc="upper center", ncol=2, columnspacing=0.8, handlelength=1.2)

for a in axes:
    a.tick_params(labelsize=6.5)
    a.xaxis.label.set_size(7)
    a.yaxis.label.set_size(7)
fig.tight_layout()
fig.savefig(OUT / "fig_exp_e.pdf")
fig.savefig(OUT / "fig_exp_e.png", dpi=200)
print("saved")
