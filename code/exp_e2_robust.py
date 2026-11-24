"""Experiment E2, robustness: violating the assumptions of the reference-channel model.

The two-channel model assumes that the target M is absent from the reference O and
independent of the occipital alpha. Under the leakage ratio 1:4 of exp_e2 we
violate each assumption in turn:
  leak_into_O   O* = O + delta T, delta in {0.1, 0.3} (1% and 9% of the target
                power appears in the reference);
  coupled       the target is made partly coherent with the occipital alpha:
                T' = sqrt(1 - rho^2) T + rho a_T * A_n, rho = 0.3, where A_n is the
                real occipital signal band-passed around its alpha peak and scaled
                to the power of T; the truth is the analytic signal of T';
  colored_noise independent 1/f (pink) sensor noise added to C3* and to O, each with
                variance equal to a fraction par of the channel variance, par = 0.2,
                while the model keeps white sensor noise.
Usage: python exp_e2_robust.py            (the three original conditions)
       python exp_e2_robust.py colored    (colored sensor noise, separate output files)
Methods: two-channel GP (hyperparameters by Whittle on 1-21 s), regression on the
reference then band-pass and Hilbert, and the one-channel GP (unaffected by O).
Eight 4 s segments per subject from 21 s.
"""
import json
import sys
from pathlib import Path

import numpy as np
from scipy.signal import hilbert

sys.path.insert(0, str(Path(__file__).parent))
from eeg_common import SUBJECTS, SEG, FS, SMModel, sample_xy, amp_if_from_draws
from eeg_twochannel import TwoChannelModel, load_pair
from exp_e2_twochannel_injected import (injected, bandpass, lagmat, hilbert_amp_if, metrics,
                                        TRAIN, SKIP, N_SEG, EDGE, NLAG)

OUT = Path(__file__).parent / "results"
LTR = 4.0
COLORED = len(sys.argv) > 1 and sys.argv[1] == "colored"
CONDITIONS = [("colored_noise", 0.2)] if COLORED else [("leak_into_O", 0.1), ("leak_into_O", 0.3), ("coupled", 0.3)]
TAG = "_colored" if COLORED else ""


def pink(n, rng):
    f = np.fft.rfftfreq(n)
    amp = np.zeros_like(f)
    amp[1:] = 1 / np.sqrt(f[1:])
    z = np.fft.irfft(amp * (rng.standard_normal(len(f)) + 1j * rng.standard_normal(len(f))), n)
    return z / z.std()


def run():
    e1 = json.load(open(OUT / "exp_e1_summary.json"))["fits"]
    rng = np.random.default_rng(77)
    rows = []
    for subj in SUBJECTS:
        xc, xo, _ = load_pair(subj, "R02")
        n = len(xc)
        f_alpha = e1[subj]["alpha_hz"]
        phi = np.radians(e1[subj]["gain_phase_deg"])
        f0 = min(f_alpha + 0.5, 13.0)
        lo, hi = max(f_alpha - 2.5, 6.0), min(f_alpha + 3.0, 15.0)
        eta = bandpass(xc, 7.0, 14.0, "bandstop")
        leak_unit = np.cos(phi) * xo + np.sin(phi) * np.imag(hilbert(xo))
        p_band = bandpass(xc, 7.0, 14.0).var()
        T0, a0, finst0 = injected(n, f0, rng)
        sT = np.sqrt(p_band / (1 + LTR) / bandpass(T0, 7.0, 14.0).var())
        T0, a0 = T0 * sT, a0 * sT
        c = np.sqrt(LTR * p_band / (1 + LTR) / bandpass(leak_unit, 7.0, 14.0).var())
        for kind, par in CONDITIONS:
            if kind == "leak_into_O":
                T, a, finst = T0, a0, finst0
                o = xo + par * T
            elif kind == "colored_noise":
                T, a, finst = T0, a0, finst0
                o = xo + np.sqrt(par) * xo.std() * pink(n, rng)
            else:
                An = bandpass(xo, max(f_alpha - 1.0, 6.0), f_alpha + 1.0)
                An = An * T0.std() / An.std()
                T = np.sqrt(1 - par ** 2) * T0 + par * An
                an = hilbert(T)
                a = np.abs(an)
                finst = np.gradient(np.unwrap(np.angle(an))) * FS / (2 * np.pi)
                o = xo
            x = T + c * leak_unit + eta
            if kind == "colored_noise":
                x = x + np.sqrt(par) * x.std() * pink(n, rng)
            tr = slice(int(TRAIN[0] * FS), int(TRAIN[1] * FS))
            two = TwoChannelModel().fit_whittle(x[tr], o[tr], rng=np.random.default_rng(0))
            single = SMModel(["background", "mu", "beta"]).fit_whittle(x[tr], rng=np.random.default_rng(0))
            Lm = lagmat(o, NLAG)
            coef, *_ = np.linalg.lstsq(Lm[tr], x[tr], rcond=None)
            rg_amp, rg_if = hilbert_amp_if(bandpass(x - Lm @ coef, lo, hi))
            for k in range(N_SEG):
                i0 = int(SKIP * FS) + k * SEG
                if i0 + SEG > n:
                    break
                sl = slice(i0, i0 + SEG)
                cs, os_ = x[sl] - x[sl].mean(), o[sl] - o[sl].mean()
                I = slice(EDGE, SEG - EDGE)
                a_t, f_t = a[sl][I], finst[sl][I]
                row = dict(subject=subj, kind=kind, par=par, segment=k)
                full = np.arange(SEG)
                two.posterior(cs, os_, full, use_o=True)
                A2, F2 = amp_if_from_draws(sample_xy(*two.mu_xy(), 400, rng))
                m1 = single.posterior(cs, full)
                A1, F1 = amp_if_from_draws(sample_xy(*m1.component_xy("mu", full), 400, rng))
                for name, A, F in (("two", A2, F2), ("single", A1, F1)):
                    alo, amed, ahi = [q[I] for q in np.percentile(A, [2.5, 50, 97.5], axis=1)]
                    fmed = np.median(F[I], axis=1)
                    row[f"{name}_amp_err"], row[f"{name}_if_err"] = metrics(amed, fmed, a_t, f_t)
                    row[f"{name}_amp_cov"] = float(np.mean((a_t >= alo) & (a_t <= ahi)))
                row["reg_amp_err"], row["reg_if_err"] = metrics(rg_amp[sl][I], rg_if[sl][I], a_t, f_t)
                rows.append(row)
            r = [q for q in rows if q["subject"] == subj and q["kind"] == kind and q["par"] == par]
            print(subj, kind, par, " ".join("%s %.3f/%.3f" % (m, np.median([q[f"{m}_amp_err"] for q in r]),
                                                              np.median([q[f"{m}_if_err"] for q in r]))
                                            for m in ("two", "single", "reg")),
                  "cov two %.2f" % np.mean([q["two_amp_cov"] for q in r]), flush=True)
    summ = {}
    for kind, par in CONDITIONS:
        r = [q for q in rows if q["kind"] == kind and q["par"] == par]
        d = {m: {"amp_err_median": float(np.median([q[f"{m}_amp_err"] for q in r])),
                 "if_err_median": float(np.median([q[f"{m}_if_err"] for q in r]))} for m in ("two", "single", "reg")}
        for m in ("two", "single"):
            cov = np.array([np.mean([q[f"{m}_amp_cov"] for q in r if q["subject"] == s]) for s in SUBJECTS])
            d[m]["amp_cov_mean"] = float(np.mean([q[f"{m}_amp_cov"] for q in r]))
            d[m]["amp_cov_se_subjects"] = float(cov.std(ddof=1) / np.sqrt(len(cov)))
        d["frac_two_better_amp_vs_reg"] = float(np.mean([q["two_amp_err"] < q["reg_amp_err"] for q in r]))
        summ[f"{kind}_{par}"] = d
    json.dump(rows, open(OUT / f"exp_e2_robust_rows{TAG}.json", "w"), indent=1)
    json.dump(summ, open(OUT / f"exp_e2_robust_summary{TAG}.json", "w"), indent=2)
    print(json.dumps(summ, indent=2))


if __name__ == "__main__":
    run()
