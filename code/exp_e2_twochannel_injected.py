"""Experiment E2: a known oscillation hidden under real occipital alpha leakage.

Semi-synthetic C3 for each subject (run R02, eyes closed):
    C3*(t) = T(t) + |c| [cos(phi) O(t) + sin(phi) HO(t)] + eta(t)
  * T      AM-FM oscillation with known a(t), f(t), centred 0.5 Hz above the
           occipital alpha peak of the subject (strong spectral overlap);
  * O      the real occipital mean (real, non-stationary, non-Gaussian alpha);
           phi is the C3/O gain phase estimated for that subject in E1;
  * eta    the real monopolar C3 with 7-14 Hz removed (band-stop), which keeps
           the real background and its broadband coherence with O.
T and |c| are scaled so that C3* has the 7-14 Hz power of the real C3, split
between T and the leak in the ratio 1:LTR, LTR in {1, 4}. Methods (amplitude and IF of T on eight 4 s segments from 21 s):
  two      two-channel GP (C3*, O), hyperparameters by Whittle on 1-21 s;
  single   one-channel GP on C3* with one oscillatory component (independent SM);
  bp       band-pass (alpha peak +/- 2.5 Hz) + Hilbert on C3*;
  reg      least-squares regression of C3* on O (lags -0.25..0.25 s, fitted on
           1-21 s), then band-pass + Hilbert on the residual;
  emd      EMD on the segment, IMF with mean IF closest to the target (oracle choice);
  memd     bivariate multivariate EMD (Rehman and Mandic) of (C3*, O), each channel
           standardized, C3 mode with median IF closest to the target (oracle choice).
"""
import json
import sys
from pathlib import Path

import numpy as np
from scipy.signal import butter, sosfiltfilt, hilbert
from PyEMD import EMD

from memd import memd

sys.path.insert(0, str(Path(__file__).parent))
from eeg_common import SUBJECTS, SEG, FS, SMModel, sample_xy, amp_if_from_draws
from eeg_twochannel import TwoChannelModel, load_pair

OUT = Path(__file__).parent / "results"
LTRS = [1.0, 4.0]
TRAIN = (1.0, 21.0)
SKIP, N_SEG, EDGE, NLAG = 21.0, 8, 40, 20
FM_DEV, FM_RATE, ENV_BW = 0.3, 0.25, 0.5


def injected(n, f0, rng):
    t = np.arange(n) / FS
    f = np.fft.rfftfreq(4 * n, 1 / FS)
    z = np.fft.irfft(np.exp(-0.5 * (f / ENV_BW) ** 2) *
                     (rng.standard_normal(len(f)) + 1j * rng.standard_normal(len(f))))[:n]
    a = np.exp(0.3 * z / z.std())
    finst = f0 + FM_DEV * np.sin(2 * np.pi * FM_RATE * t + rng.uniform(0, 2 * np.pi))
    phase = 2 * np.pi * np.cumsum(finst) / FS + rng.uniform(0, 2 * np.pi)
    return a * np.cos(phase), a, finst


def bandpass(x, lo, hi, kind="band"):
    sos = butter(4, [lo, hi], btype=kind, fs=FS, output="sos")
    return sosfiltfilt(sos, x)


def lagmat(o, nlag):
    n = len(o)
    cols = []
    for L in range(-nlag, nlag + 1):
        v = np.zeros(n)
        if L >= 0:
            v[L:] = o[:n - L]
        else:
            v[:L] = o[-L:]
        cols.append(v)
    return np.column_stack(cols)


def hilbert_amp_if(x):
    an = hilbert(x)
    return np.abs(an), np.gradient(np.unwrap(np.angle(an))) * FS / (2 * np.pi)


def metrics(a_est, f_est, a_t, f_t):
    return (float(np.sqrt(np.mean((a_est - a_t) ** 2)) / np.sqrt(np.mean(a_t ** 2))),
            float(np.median(np.abs(f_est - f_t))))


def run():
    e1 = json.load(open(OUT / "exp_e1_summary.json"))["fits"]
    rng = np.random.default_rng(43)
    rows = []
    example = None
    for subj in SUBJECTS:
        xc, xo, _ = load_pair(subj, "R02")
        n = len(xc)
        f_alpha = e1[subj]["alpha_hz"]
        phi = np.radians(e1[subj]["gain_phase_deg"])
        f0 = min(f_alpha + 0.5, 13.0)
        lo, hi = max(f_alpha - 2.5, 6.0), min(f_alpha + 3.0, 15.0)
        eta = bandpass(xc, 7.0, 14.0, "bandstop")
        leak_unit = np.cos(phi) * xo + np.sin(phi) * np.imag(hilbert(xo))
        for ltr in LTRS:
            T, a, finst = injected(n, f0, rng)
            p_band = bandpass(xc, 7.0, 14.0).var()  # real C3 power in 7-14 Hz
            sT = np.sqrt(p_band / (1 + ltr) / bandpass(T, 7.0, 14.0).var())
            T, a = T * sT, a * sT
            p_leak = bandpass(leak_unit, 7.0, 14.0).var()
            c = np.sqrt(ltr * p_band / (1 + ltr) / p_leak)
            x = T + c * leak_unit + eta
            tr = slice(int(TRAIN[0] * FS), int(TRAIN[1] * FS))
            two = TwoChannelModel().fit_whittle(x[tr], xo[tr], rng=np.random.default_rng(0))
            single = SMModel(["background", "mu", "beta"]).fit_whittle(x[tr], rng=np.random.default_rng(0))
            # regression on O, fitted on the training stretch
            Ltr = lagmat(xo, NLAG)
            beta_reg, *_ = np.linalg.lstsq(Ltr[tr], x[tr], rcond=None)
            resid = x - Ltr @ beta_reg
            bp_amp, bp_if = hilbert_amp_if(bandpass(x, lo, hi))
            rg_amp, rg_if = hilbert_amp_if(bandpass(resid, lo, hi))
            for k in range(N_SEG):
                i0 = int(SKIP * FS) + k * SEG
                if i0 + SEG > n:
                    break
                sl = slice(i0, i0 + SEG)
                cs, os_ = x[sl] - x[sl].mean(), xo[sl] - xo[sl].mean()
                I = slice(EDGE, SEG - EDGE)
                a_t, f_t = a[sl][I], finst[sl][I]
                row = dict(subject=subj, ltr=ltr, segment=k, f0=f0)
                full = np.arange(SEG)
                # two-channel GP
                two.posterior(cs, os_, full, use_o=True)
                amp, fi = amp_if_from_draws(sample_xy(*two.mu_xy(), 400, rng))
                for name, (A, F) in {"two": (amp, fi)}.items():
                    alo, amed, ahi = [q[I] for q in np.percentile(A, [2.5, 50, 97.5], axis=1)]
                    flo, fmed, fhi = [q[I] for q in np.percentile(F, [2.5, 50, 97.5], axis=1)]
                    row[f"{name}_amp_err"], row[f"{name}_if_err"] = metrics(amed, fmed, a_t, f_t)
                    row[f"{name}_amp_cov"] = float(np.mean((a_t >= alo) & (a_t <= ahi)))
                    row[f"{name}_if_cov"] = float(np.mean((f_t >= flo) & (f_t <= fhi)))
                # same hyperparameters, C3* only: the honest single-channel posterior
                two.posterior(cs, os_, full, use_o=False)
                amp1, fi1 = amp_if_from_draws(sample_xy(*two.mu_xy(), 400, rng))
                # one-channel GP with its own fit (independent components)
                m1 = single.posterior(cs, full)
                amp2, fi2 = amp_if_from_draws(sample_xy(*m1.component_xy("mu", full), 400, rng))
                for name, A, F in (("twoC3only", amp1, fi1), ("single", amp2, fi2)):
                    alo, amed, ahi = [q[I] for q in np.percentile(A, [2.5, 50, 97.5], axis=1)]
                    flo, fmed, fhi = [q[I] for q in np.percentile(F, [2.5, 50, 97.5], axis=1)]
                    row[f"{name}_amp_err"], row[f"{name}_if_err"] = metrics(amed, fmed, a_t, f_t)
                    row[f"{name}_amp_cov"] = float(np.mean((a_t >= alo) & (a_t <= ahi)))
                    row[f"{name}_if_cov"] = float(np.mean((f_t >= flo) & (f_t <= fhi)))
                    row[f"{name}_amp_relwidth"] = float(np.median((ahi - alo) / np.maximum(amed, 1e-9)))
                row["two_amp_relwidth"] = float(np.median(
                    (np.percentile(amp[I], 97.5, axis=1) - np.percentile(amp[I], 2.5, axis=1))
                    / np.maximum(np.median(amp[I], axis=1), 1e-9)))
                row["bp_amp_err"], row["bp_if_err"] = metrics(bp_amp[sl][I], bp_if[sl][I], a_t, f_t)
                row["reg_amp_err"], row["reg_if_err"] = metrics(rg_amp[sl][I], rg_if[sl][I], a_t, f_t)
                # EMD with oracle IMF choice
                imfs = EMD().emd(cs)
                best = None
                for imf in imfs:
                    ea, ef = hilbert_amp_if(imf)
                    d = abs(np.median(ef[I]) - f0)
                    if best is None or d < best[0]:
                        best = (d, ea, ef)
                row["emd_amp_err"], row["emd_if_err"] = metrics(best[1][I], best[2][I], a_t, f_t)
                sc, so = cs.std(), os_.std()
                mimfs, _ = memd(np.column_stack([cs / sc, os_ / so]))
                best = None
                for imf in mimfs:
                    ea, ef = hilbert_amp_if(imf[:, 0] * sc)
                    d = abs(np.median(ef[I]) - f0)
                    if best is None or d < best[0]:
                        best = (d, ea, ef)
                row["memd_amp_err"], row["memd_if_err"] = metrics(best[1][I], best[2][I], a_t, f_t)
                rows.append(row)
                if example is None and ltr == 4.0 and subj == "S004" and k == 1:
                    example = dict(t=(np.arange(SEG)[I] / FS).tolist(), a=a_t.tolist(), f=f_t.tolist(),
                                   two=[np.percentile(amp[I], q, axis=1).tolist() for q in (2.5, 50, 97.5)],
                                   two_if=[np.percentile(fi[I], q, axis=1).tolist() for q in (2.5, 50, 97.5)],
                                   single=[np.percentile(amp2[I], q, axis=1).tolist() for q in (2.5, 50, 97.5)],
                                   bp=bp_amp[sl][I].tolist(), reg=rg_amp[sl][I].tolist(),
                                   bp_if=bp_if[sl][I].tolist(), reg_if=rg_if[sl][I].tolist())
            r = [x_ for x_ in rows if x_["subject"] == subj and x_["ltr"] == ltr]
            print(subj, "LTR", ltr, " ".join(
                "%s %.2f/%.2f" % (mname, np.median([q[f"{mname}_amp_err"] for q in r]),
                                  np.median([q[f"{mname}_if_err"] for q in r]))
                for mname in ("two", "twoC3only", "single", "bp", "reg", "emd", "memd")),
                "cov two %.2f single %.2f" % (np.mean([q["two_amp_cov"] for q in r]), np.mean([q["single_amp_cov"] for q in r])),
                flush=True)
    methods = ("two", "twoC3only", "single", "bp", "reg", "emd", "memd")
    summ = {}
    for ltr in LTRS:
        r = [x_ for x_ in rows if x_["ltr"] == ltr]
        d = {}
        for mname in methods:
            d[mname] = {"amp_err_median": float(np.median([q[f"{mname}_amp_err"] for q in r])),
                        "if_err_median": float(np.median([q[f"{mname}_if_err"] for q in r])),
                        "if_err_p90": float(np.percentile([q[f"{mname}_if_err"] for q in r], 90))}
            if f"{mname}_amp_cov" in r[0]:
                d[mname].update(amp_cov_mean=float(np.mean([q[f"{mname}_amp_cov"] for q in r])),
                                amp_cov_median=float(np.median([q[f"{mname}_amp_cov"] for q in r])),
                                if_cov_mean=float(np.mean([q[f"{mname}_if_cov"] for q in r])),
                                if_cov_median=float(np.median([q[f"{mname}_if_cov"] for q in r])),
                                amp_relwidth_median=float(np.median([q[f"{mname}_amp_relwidth"] for q in r])))
        for mname in ("single", "bp", "reg", "emd", "memd"):
            d[f"frac_two_better_amp_vs_{mname}"] = float(np.mean([q["two_amp_err"] < q[f"{mname}_amp_err"] for q in r]))
            d[f"frac_two_better_if_vs_{mname}"] = float(np.mean([q["two_if_err"] < q[f"{mname}_if_err"] for q in r]))
        summ[f"LTR_{ltr:g}"] = d
    summ["n_rows"] = len(rows)
    json.dump(rows, open(OUT / "exp_e2_rows.json", "w"), indent=1)
    json.dump(summ, open(OUT / "exp_e2_summary.json", "w"), indent=2)
    json.dump(example, open(OUT / "exp_e2_example.json", "w"))
    print(json.dumps(summ, indent=2))


if __name__ == "__main__":
    run()
