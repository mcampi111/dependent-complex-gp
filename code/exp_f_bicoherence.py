"""Test of the second-order scope: bicoherence of C3 at the mu rhythm.

A Gaussian (second-order) model cannot represent phase coupling between a rhythm
at f and its harmonic at 2f, which a non-sinusoidal (arc-shaped) mu rhythm would
produce. Such coupling shows as bicoherence at (f, f). For each subject we
compute the bicoherence of C3 at (f, f) for f within 1 Hz of the C3 spectral peak
between 8 and 13 Hz (statistic: the maximum over that range), and compare it with
200 phase-randomized surrogates, which keep the power spectrum (so they are
exactly what a stationary Gaussian model with that spectrum produces) and
destroy phase coupling. Signals: the small Laplacian at C3 in eyes-open rest (R01,
Section VII-D) and monopolar C3 in eyes-closed rest (R02, Section VII-E).
"""
import json
import sys
from pathlib import Path

import numpy as np
from scipy.signal import welch

sys.path.insert(0, str(Path(__file__).parent))
from eeg_common import SUBJECTS, FS, load_c3_laplacian
from eeg_twochannel import load_pair

OUT = Path(__file__).parent / "results"
NWIN = int(2 * FS)        # 2 s windows, 0.5 Hz resolution
NSURR = 200


def bicoherence_diag(x, freqs_idx):
    step = NWIN // 2
    w = np.hanning(NWIN)
    segs = [x[i:i + NWIN] for i in range(0, len(x) - NWIN + 1, step)]
    X = np.array([np.fft.rfft(w * (s - s.mean())) for s in segs])
    out = []
    for k in freqs_idx:
        if 2 * k >= X.shape[1]:
            out.append(np.nan)
            continue
        t = X[:, k] * X[:, k] * np.conj(X[:, 2 * k])
        num = np.abs(t.sum()) ** 2
        den = np.sum(np.abs(X[:, k] * X[:, k]) ** 2) * np.sum(np.abs(X[:, 2 * k]) ** 2)
        out.append(num / den)
    return np.array(out)


def surrogate(x, rng):
    F = np.fft.rfft(x)
    ph = rng.uniform(0, 2 * np.pi, len(F))
    ph[0] = 0
    if len(x) % 2 == 0:
        ph[-1] = 0
    return np.fft.irfft(np.abs(F) * np.exp(1j * (np.angle(F) + ph)), n=len(x))


def test(x, rng):
    f, P = welch(x, fs=FS, nperseg=NWIN)
    band = (f >= 8) & (f <= 13)
    fp = f[band][np.argmax(P[band])]
    fr = np.fft.rfftfreq(NWIN, 1 / FS)
    idx = np.where(np.abs(fr - fp) <= 1.0)[0]
    obs = np.nanmax(bicoherence_diag(x, idx))
    null = np.array([np.nanmax(bicoherence_diag(surrogate(x, rng), idx)) for _ in range(NSURR)])
    return dict(peak_hz=float(fp), bic=float(obs), null_q95=float(np.quantile(null, 0.95)),
                p=float((1 + np.sum(null >= obs)) / (NSURR + 1)))


def run():
    rng = np.random.default_rng(3)
    res = {"R01_laplacian": {}, "R02_monopolar": {}}
    for s in SUBJECTS:
        x = load_c3_laplacian(s)
        res["R01_laplacian"][s] = test(x, rng)
        xc, _, _ = load_pair(s, "R02")
        res["R02_monopolar"][s] = test(xc, rng)
        print(s, {k: {a: round(b, 3) for a, b in v[s].items()} for k, v in res.items()}, flush=True)
    summ = {}
    for k, v in res.items():
        ps = np.array([v[s]["p"] for s in SUBJECTS])
        summ[k] = dict(n_p_below_0_05=int((ps < 0.05).sum()),
                       n_p_below_0_005=int((ps < 0.005).sum()),     # Bonferroni over 10 subjects
                       median_bic=float(np.median([v[s]["bic"] for s in SUBJECTS])),
                       median_null_q95=float(np.median([v[s]["null_q95"] for s in SUBJECTS])))
    json.dump({"per_subject": res, "summary": summ}, open(OUT / "exp_f_bicoherence.json", "w"), indent=2)
    print(json.dumps(summ, indent=2))


if __name__ == "__main__":
    run()
