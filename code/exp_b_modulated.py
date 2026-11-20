"""Experiment B, modulated variant: when the parametric model is misspecified.

As in exp_b_two_tones, but each tone has a slow amplitude modulation (+/-40%)
and a slow frequency modulation (+/-0.003 cycles per sample), with independent
random phases. Equal amplitudes (a = 1), the 17 frequency ratios of the coarse
grid, three replicates each. Methods: EMD (first IMF), the GP of exp_b (two
spectral-mixture components, maximum marginal likelihood), and the joint
least-squares fit of two sinusoids (now misspecified). Truth: the modulated
high-frequency tone.
"""
import json
import sys
from pathlib import Path

import numpy as np
from PyEMD import EMD

sys.path.insert(0, str(Path(__file__).parent))
from exp_b_two_tones import N, F1, NOISE_SD, INTERIOR, fit_gp, posterior_high, fit_nls

OUT = Path(__file__).parent / "results"
RATIOS = np.round(np.linspace(0.15, 0.95, 17), 3)
REPS = 3
AM_DEPTH, AM_RATE, FM_DEV, FM_RATE = 0.4, 0.004, 0.003, 0.003


def tone(f0, t, rng):
    am = 1 + AM_DEPTH * np.sin(2 * np.pi * AM_RATE * t + rng.uniform(0, 2 * np.pi))
    finst = f0 + FM_DEV * np.sin(2 * np.pi * FM_RATE * t + rng.uniform(0, 2 * np.pi))
    return am * np.cos(2 * np.pi * np.cumsum(finst) + rng.uniform(0, 2 * np.pi))


def run():
    rng = np.random.default_rng(31)
    t = np.arange(N)
    res = {k: np.zeros((REPS, len(RATIOS))) for k in
           ["emd_err", "gp_err", "gp_cover", "nls_err", "nls_cover"]}
    for j, f in enumerate(RATIOS):
        for r in range(REPS):
            c1 = tone(F1, t, rng)
            c2 = tone(f * F1, t, rng)
            x = c1 + c2 + NOISE_SD * rng.standard_normal(N)
            rms = np.sqrt((c1[INTERIOR] ** 2).mean())
            imfs = EMD().emd(x)
            est = imfs[0] if imfs.ndim > 1 else imfs
            res["emd_err"][r, j] = np.sqrt(((est - c1)[INTERIOR] ** 2).mean()) / rms
            mean, v = posterior_high(x, fit_gp(x, rng))
            e = (mean - c1)[INTERIOR]
            res["gp_err"][r, j] = np.sqrt((e ** 2).mean()) / rms
            res["gp_cover"][r, j] = float((np.abs(e) <= 1.96 * np.sqrt(v[INTERIOR])).mean())
            high, hsd, _ = fit_nls(x)
            e = (high - c1)[INTERIOR]
            res["nls_err"][r, j] = np.sqrt((e ** 2).mean()) / rms
            res["nls_cover"][r, j] = float((np.abs(e) <= 1.96 * hsd[INTERIOR]).mean())
        print(f"ratio {f}: " + " ".join(f"{k} {np.median(res[k][:, j]):.3f}" for k in res), flush=True)
    np.savez(OUT / "exp_b_modulated.npz", ratios=RATIOS, **res)
    summ = {}
    for name, sel in [("f<=0.5", RATIOS <= 0.5), ("0.5<f<0.8", (RATIOS > 0.5) & (RATIOS < 0.8)),
                      ("f>=0.8", RATIOS >= 0.8), ("all", RATIOS > 0)]:
        summ[name] = {k: float(np.median(v[:, sel])) for k, v in res.items()}
        summ[name]["gp_cover_mean"] = float(res["gp_cover"][:, sel].mean())
        summ[name]["nls_cover_mean"] = float(res["nls_cover"][:, sel].mean())
    summ["frac_gp_better_than_nls"] = float(np.mean(res["gp_err"] < res["nls_err"]))
    (OUT / "exp_b_modulated_summary.json").write_text(json.dumps(summ, indent=2))
    print(json.dumps(summ, indent=2))


if __name__ == "__main__":
    run()
