"""Experiment D2: a known oscillation injected into real resting EEG.

A theta-band AM-FM oscillation with known instantaneous amplitude a(t) and
frequency f(t) is added to the C3 Laplacian of each subject, at two in-band
signal-to-noise ratios (power of the injected signal over the power of the EEG
in 4-7 Hz). We compare
  * band-pass (4-7 Hz, 4th-order Butterworth, zero phase) + Hilbert transform,
    the standard practice for EEG oscillations;
  * the GP with background, target, mu and beta components, hyperparameters
    estimated from the first 20 s (Whittle likelihood), evaluated on four
    later 4 s segments.
Metrics on the segment interior: relative amplitude error, amplitude coverage
of the GP 95% band, instantaneous-frequency error (median absolute, Hz) and
frequency coverage.
"""
import json
import sys
from pathlib import Path

import numpy as np
from scipy.signal import butter, sosfiltfilt, hilbert

sys.path.insert(0, str(Path(__file__).parent))
from eeg_common import (SUBJECTS, SEG, FS, SMModel, load_c3_laplacian,
                        sample_xy, amp_if_from_draws)

OUT = Path(__file__).parent / "results"
NAMES = ["background", "target", "mu", "beta"]
SNRS = [0.5, 2.0]
N_SEG, SKIP, EDGE = 4, 21.0, 40
F0, FM_DEV, FM_RATE, ENV_BW = 5.5, 0.3, 0.25, 0.5


def injected(n, rng):
    t = np.arange(n) / FS
    f = np.fft.rfftfreq(4 * n, 1 / FS)
    z = np.fft.irfft(np.exp(-0.5 * (f / ENV_BW) ** 2) *
                     (rng.standard_normal(len(f)) + 1j * rng.standard_normal(len(f))))[:n]
    a = np.exp(0.3 * z / z.std())
    finst = F0 + FM_DEV * np.sin(2 * np.pi * FM_RATE * t + rng.uniform(0, 2 * np.pi))
    phase = 2 * np.pi * np.cumsum(finst) / FS + rng.uniform(0, 2 * np.pi)
    return a * np.cos(phase), a, finst


def band_power(x):
    sos = butter(4, [4.0, 7.0], btype="band", fs=FS, output="sos")
    return sosfiltfilt(sos, x).var()


def run():
    rng = np.random.default_rng(41)
    rows = []
    example = None
    sos = butter(4, [4.0, 7.0], btype="band", fs=FS, output="sos")
    for subj in SUBJECTS:
        eeg = load_c3_laplacian(subj)
        for snr in SNRS:
            s, a, finst = injected(len(eeg), rng)
            scale = np.sqrt(snr * band_power(eeg) / band_power(s))
            s, a = s * scale, a * scale
            x_all = eeg + s
            # standard practice: band-pass + Hilbert on the whole recording
            an = hilbert(sosfiltfilt(sos, x_all))
            hb_amp = np.abs(an)
            hb_if = np.gradient(np.unwrap(np.angle(an))) * FS / (2 * np.pi)
            model = SMModel(NAMES).fit_whittle(x_all[:int(20 * FS)], rng=rng)
            for k in range(N_SEG):
                i0 = int(SKIP * FS) + k * SEG
                sl = slice(i0, i0 + SEG)
                x = x_all[sl] - x_all[sl].mean()
                obs = np.arange(SEG)
                m = model.posterior(x, obs)
                mxy, cxy = m.component_xy("target", obs)
                amp, fi = amp_if_from_draws(sample_xy(mxy, cxy, 400, rng))
                I = slice(EDGE, SEG - EDGE)
                a_t, f_t = a[sl][I], finst[sl][I]
                alo, amed, ahi = [q[I] for q in np.percentile(amp, [2.5, 50, 97.5], axis=1)]
                flo, fmed, fhi = [q[I] for q in np.percentile(fi, [2.5, 50, 97.5], axis=1)]
                arms = np.sqrt((a_t ** 2).mean())
                rows.append({
                    "subject": subj, "snr": snr, "segment": k,
                    "target_fit_hz": float(model.comps[1][0]),
                    "hilbert_amp_err": float(np.sqrt(((hb_amp[sl][I] - a_t) ** 2).mean()) / arms),
                    "gp_amp_err": float(np.sqrt(((amed - a_t) ** 2).mean()) / arms),
                    "gp_amp_cover": float(((a_t >= alo) & (a_t <= ahi)).mean()),
                    "gp_amp_relwidth": float((ahi - alo).mean() / arms),
                    "hilbert_if_mae": float(np.median(np.abs(hb_if[sl][I] - f_t))),
                    "gp_if_mae": float(np.median(np.abs(fmed - f_t))),
                    "hilbert_if_p90": float(np.percentile(np.abs(hb_if[sl][I] - f_t), 90)),
                    "gp_if_p90": float(np.percentile(np.abs(fmed - f_t), 90)),
                    "gp_if_cover": float(((f_t >= flo) & (f_t <= fhi)).mean()),
                })
                if example is None and snr == 0.5 and subj == "S001" and k == 0:
                    example = {"t": (np.arange(SEG) / FS).tolist(), "x": x.tolist(),
                               "a": a[sl].tolist(), "f": finst[sl].tolist(),
                               "hb_amp": hb_amp[sl].tolist(), "hb_if": hb_if[sl].tolist(),
                               "amp_q": np.percentile(amp, [2.5, 50, 97.5], axis=1).tolist(),
                               "if_q": np.percentile(fi, [2.5, 50, 97.5], axis=1).tolist()}
        print(subj, "done", flush=True)
    (OUT / "exp_d2_rows.json").write_text(json.dumps(rows, indent=1))
    (OUT / "exp_d2_example.json").write_text(json.dumps(example))
    keys = [k for k in rows[0] if k not in ("subject", "snr", "segment")]
    summary = {}
    for snr in SNRS:
        r = [q for q in rows if q["snr"] == snr]
        summary[f"snr={snr}"] = {k: float(np.median([q[k] for q in r])) for k in keys}
        summary[f"snr={snr}"]["gp_amp_cover_mean"] = float(np.mean([q["gp_amp_cover"] for q in r]))
        summary[f"snr={snr}"]["gp_if_cover_mean"] = float(np.mean([q["gp_if_cover"] for q in r]))
        summary[f"snr={snr}"]["frac_segments_gp_amp_better"] = float(np.mean(
            [q["gp_amp_err"] < q["hilbert_amp_err"] for q in r]))
        summary[f"snr={snr}"]["frac_segments_gp_if_better"] = float(np.mean(
            [q["gp_if_mae"] < q["hilbert_if_mae"] for q in r]))
    (OUT / "exp_d2_summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    run()
