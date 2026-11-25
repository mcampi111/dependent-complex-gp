"""Wall-clock costs and the width of instantaneous-frequency bands against amplitude (Experiment E2).

Part 1: wall-clock time of the two-channel Whittle fit and of one posterior (conditioning and
400 draws) on a 4 s segment (N = 320 per channel, PN = 640), and of a one-channel posterior.
Part 2: for the two-channel GP at leakage 1:1, the width of the 95% band of the instantaneous
frequency at each interior sample, against the posterior median amplitude: the ratio of the
median width in the lowest amplitude decile of each segment to that in the other samples, and
the Spearman correlation between width and amplitude.
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
from scipy.signal import hilbert
from scipy.stats import spearmanr

sys.path.insert(0, str(Path(__file__).parent))
from eeg_common import SUBJECTS, SEG, FS, SMModel, sample_xy, amp_if_from_draws
from eeg_twochannel import TwoChannelModel, load_pair
from exp_e2_twochannel_injected import injected, bandpass, TRAIN, SKIP, N_SEG, EDGE

OUT = Path(__file__).parent / "results"


def run():
    e1 = json.load(open(OUT / "exp_e1_summary.json"))["fits"]
    rng = np.random.default_rng(91)
    t_fit, t_post, t_post1 = [], [], []
    ratios, rhos, w_low, w_rest = [], [], [], []
    for subj in SUBJECTS:
        xc, xo, _ = load_pair(subj, "R02")
        n = len(xc)
        f_alpha = e1[subj]["alpha_hz"]
        phi = np.radians(e1[subj]["gain_phase_deg"])
        f0 = min(f_alpha + 0.5, 13.0)
        eta = bandpass(xc, 7.0, 14.0, "bandstop")
        leak_unit = np.cos(phi) * xo + np.sin(phi) * np.imag(hilbert(xo))
        ltr = 1.0
        T, a, _ = injected(n, f0, rng)
        p_band = bandpass(xc, 7.0, 14.0).var()
        T = T * np.sqrt(p_band / (1 + ltr) / bandpass(T, 7.0, 14.0).var())
        c = np.sqrt(ltr * p_band / (1 + ltr) / bandpass(leak_unit, 7.0, 14.0).var())
        x = T + c * leak_unit + eta
        tr = slice(int(TRAIN[0] * FS), int(TRAIN[1] * FS))
        t0 = time.perf_counter()
        two = TwoChannelModel().fit_whittle(x[tr], xo[tr], rng=np.random.default_rng(0))
        t_fit.append(time.perf_counter() - t0)
        single = SMModel(["background", "mu", "beta"]).fit_whittle(x[tr], rng=np.random.default_rng(0))
        for k in range(N_SEG):
            s0 = int(SKIP * FS) + k * SEG
            if s0 + SEG > n:
                break
            sl = slice(s0, s0 + SEG)
            cs, os_ = x[sl] - x[sl].mean(), xo[sl] - xo[sl].mean()
            full = np.arange(SEG)
            t0 = time.perf_counter()
            two.posterior(cs, os_, full, use_o=True)
            A, F = amp_if_from_draws(sample_xy(*two.mu_xy(), 400, rng))
            t_post.append(time.perf_counter() - t0)
            t0 = time.perf_counter()
            m1 = single.posterior(cs, full)
            sample_xy(*m1.component_xy("mu", full), 400, rng)
            t_post1.append(time.perf_counter() - t0)
            I = slice(EDGE, SEG - EDGE)
            amed = np.median(A, axis=1)[I]
            flo, fhi = np.percentile(F, [2.5, 97.5], axis=1)
            w = (fhi - flo)[I]
            q = amed <= np.quantile(amed, 0.1)
            ratios.append(float(np.median(w[q]) / np.median(w[~q])))
            rhos.append(float(spearmanr(w, amed).correlation))
            w_low.append(float(np.median(w[q])))
            w_rest.append(float(np.median(w[~q])))
        print(subj, "fit %.1fs post %.2fs ratio %.2f rho %.2f" % (t_fit[-1], np.median(t_post), np.median(ratios[-8:]),
                                                                  np.median(rhos[-8:])), flush=True)
    summ = dict(fit_s_median=float(np.median(t_fit)), post_two_s_median=float(np.median(t_post)),
                post_one_s_median=float(np.median(t_post1)),
                if_width_ratio_lowdecile_median=float(np.median(ratios)),
                if_width_ratio_range=[float(np.percentile(ratios, 10)), float(np.percentile(ratios, 90))],
                if_width_lowdecile_hz_median=float(np.median(w_low)), if_width_rest_hz_median=float(np.median(w_rest)),
                spearman_width_amp_median=float(np.median(rhos)),
                frac_segments_negative_rho=float(np.mean(np.array(rhos) < 0)),
                n_segments=len(ratios), cpu="single core")
    json.dump(summ, open(OUT / "exp_i_timing_ifbands.json", "w"), indent=1)
    print(json.dumps(summ, indent=1))


if __name__ == "__main__":
    run()
