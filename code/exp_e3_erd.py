"""Experiment E3: mu desynchronization during real hand movement (runs R03, R07, R11).

R03 alternates rest (T0) with left-fist (T1) and right-fist (T2) movement, about
4.1 s each. Right-hand movement should lower the mu power over the left
sensorimotor cortex (C3). We report the standard percent change of power
(Pfurtscheller), ERD = P_T2 / P_T0 - 1 < 0, and the lateralization against the
ipsilateral hand, LAT = P_T2 / P_T1 - 1 < 0.

GP estimate. The two-channel model (monopolar C3 + occipital mean) is fitted by
Whittle on the whole run, with the mu width bounded below at 0.5 Hz (twice the
frequency resolution of a 4 s epoch). A movement changes the power of the mu component, so
each condition c gets its own mu variance v_M exp(s_c), every other hyperparameter
fixed. The exact likelihood of each 4 s epoch is evaluated on a grid of s and
summed over the epochs of a condition; with a flat prior on the power v_M exp(s)
this gives the posterior of s_c, and ERD = exp(s_T2 - s_T0) - 1 has a posterior
with credible interval and P(ERD < 0). This is done given C3 and O (two) and given C3 only with
the same hyperparameters (twoC3only).
Contrast with the posterior path (two_path): the squared instantaneous amplitude
of the posterior of M averaged over each epoch. It shrinks the contrast toward zero,
because the undetermined part D of Proposition 4 is the same in every epoch.
Baselines (ratio of mean band power over 0.5-3.5 s, interval by bootstrap
over epochs): bp (8-13 Hz + Hilbert, monopolar C3), reg (regression on
O, lags +/-0.25 s, then bp), lap (bp on the small Laplacian at C3, the spatial
filter reference, which needs four neighbouring electrodes).
"""
import json
import sys
from pathlib import Path

import numpy as np
from scipy.signal import butter, sosfiltfilt, hilbert

sys.path.insert(0, str(Path(__file__).parent))
from eeg_common import SUBJECTS, SEG, FS, sample_xy, amp_if_from_draws
from eeg_twochannel import TwoChannelModel, load_pair
from exp_e2_twochannel_injected import lagmat, NLAG

OUT = Path(__file__).parent / "results"
EDGE, NDRAW, NBOOT = 40, 200, 2000
# a 4 s epoch resolves 0.25 Hz; a narrower mu line would carry less than one degree
# of freedom per epoch about its power, so the mu width is bounded below at 0.5 Hz
MU_BOUNDS = (7.0, 13.5, 0.5, 1.5)
# the real-fist task is repeated in runs 3, 7 and 11; all three are pooled
RUNS = ("R03", "R07", "R11")


def bp_amp(x, lo=8.0, hi=13.0):
    sos = butter(4, [lo, hi], btype="band", fs=FS, output="sos")
    return np.abs(hilbert(sosfiltfilt(sos, x)))


def boot_ratio(v, cls, a, b, rng):
    va, vb = v[cls == a], v[cls == b]
    est = float(va.mean() / vb.mean() - 1)
    bs = [rng.choice(va, len(va)).mean() / rng.choice(vb, len(vb)).mean() - 1 for _ in range(NBOOT)]
    bs = np.array(bs)
    return dict(est=est, ci=[float(q) for q in np.percentile(bs, [2.5, 97.5])], P_neg=float(np.mean(bs < 0)))


def grid_post(ll_sum, grid):
    # flat prior on the power v_M exp(s): Jacobian exp(s)
    lp = ll_sum + grid
    w = np.exp(lp - lp.max())
    return w / w.sum()


def contrast_from_grid(grid, wa, wb, rng, n=20000):
    d = np.exp(rng.choice(grid, n, p=wa) - rng.choice(grid, n, p=wb)) - 1
    return dict(est=float(np.median(d)), ci=[float(q) for q in np.percentile(d, [2.5, 97.5])],
                P_neg=float(np.mean(d < 0)))


def run():
    rng = np.random.default_rng(11)
    out = {}
    for subj in SUBJECTS:
        runs = [load_pair(subj, r) + (load_pair(subj, r, c3="laplacian")[0],) for r in RUNS]
        # hyperparameters describe rest: Whittle on the T0 blocks of all runs, concatenated
        xc_r, xo_r = [], []
        for xc, xo, ann, _ in runs:
            for on, d in zip(ann.onset, ann.description):
                i0 = int(round(on * FS))
                if d == "T0" and i0 + SEG <= len(xc):
                    xc_r.append(xc[i0:i0 + SEG] - xc[i0:i0 + SEG].mean())
                    xo_r.append(xo[i0:i0 + SEG] - xo[i0:i0 + SEG].mean())
        m = TwoChannelModel(mu_bounds=MU_BOUNDS).fit_whittle(np.concatenate(xc_r), np.concatenate(xo_r),
                                                             rng=np.random.default_rng(0))
        I = slice(EDGE, SEG - EDGE)
        cls, ll = [], {"two": [], "twoC3only": []}
        pt = {k: [] for k in ("two_path", "bp", "reg", "lap")}
        runid, onsets = [], []
        for ri, (xc, xo, ann, xl) in enumerate(runs):
            Lm = lagmat(xo, NLAG)
            coef, *_ = np.linalg.lstsq(Lm, xc, rcond=None)          # regression on O, per run
            a_bp, a_reg, a_lap = bp_amp(xc), bp_amp(xc - Lm @ coef), bp_amp(xl)
            for on, desc in zip(ann.onset, ann.description):
                i0 = int(round(on * FS))
                if i0 + SEG > len(xc):
                    continue
                sl = slice(i0, i0 + SEG)
                c, o = xc[sl] - xc[sl].mean(), xo[sl] - xo[sl].mean()
                cls.append(desc)
                runid.append(ri)
                onsets.append(float(on))
                for name, use_o in (("two", True), ("twoC3only", False)):
                    grid, l_ = m.mu_logscale(c, o, use_o=use_o)
                    ll[name].append(l_)
                m.posterior(c, o, np.arange(SEG), use_o=True)
                amp, _ = amp_if_from_draws(sample_xy(*m.mu_xy(), NDRAW, rng))
                pt["two_path"].append(float(np.median((amp[I] ** 2).mean(axis=0))))
                for name, a in (("bp", a_bp), ("reg", a_reg), ("lap", a_lap)):
                    pt[name].append(float((a[sl][I] ** 2).mean()))
        cls = np.array(cls)
        np.savez(OUT / f"exp_e3_blocks_{subj}.npz", grid=grid, cls=cls, run=np.array(runid), onset=np.array(onsets),
                 ll_two=np.array(ll["two"]), ll_c3=np.array(ll["twoC3only"]))
        res = dict(n_T0=int((cls == "T0").sum()), n_T1=int((cls == "T1").sum()),
                   n_T2=int((cls == "T2").sum()), fit=m.summary())
        for name in ("two", "twoC3only"):
            L_ = np.array(ll[name])
            W = {k: grid_post(L_[cls == k].sum(0), grid) for k in ("T0", "T1", "T2")}
            res[name] = dict(ERD=contrast_from_grid(grid, W["T2"], W["T0"], rng),
                             LAT=contrast_from_grid(grid, W["T2"], W["T1"], rng),
                             s_post_median={k: float(grid[np.searchsorted(np.cumsum(W[k]), 0.5)]) for k in W})
        for name, v in pt.items():
            v = np.array(v)
            res[name] = dict(ERD=boot_ratio(v, cls, "T2", "T0", rng), LAT=boot_ratio(v, cls, "T2", "T1", rng))
        out[subj] = res
        print(subj, "mu %.1f Hz sd %.2f leak %.2f coh %.2f |" % (
            res["fit"]["mu_hz"], res["fit"]["mu_sd"], res["fit"]["leak_share_7_13"], res["fit"]["max_coh_7_13"]),
            " ".join("%s %.2f [%.2f,%.2f] P%.2f" % (k, res[k]["ERD"]["est"], *res[k]["ERD"]["ci"], res[k]["ERD"]["P_neg"])
                     for k in ("two", "twoC3only", "two_path", "bp", "reg", "lap")), flush=True)
    methods = ("two", "twoC3only", "two_path", "bp", "reg", "lap")
    summ = {}
    lapE = np.array([out[s]["lap"]["ERD"]["est"] for s in SUBJECTS])
    for k in methods:
        d = {}
        for c in ("ERD", "LAT"):
            e = np.array([out[s][k][c]["est"] for s in SUBJECTS])
            d[c + "_median"] = float(np.median(e))
            d[c + "_n_neg"] = int((e < 0).sum())
            d[c + "_n_ci_below_0"] = int(sum(out[s][k][c]["ci"][1] < 0 for s in SUBJECTS))
            d[c + "_median_ci_width"] = float(np.median([np.diff(out[s][k][c]["ci"])[0] for s in SUBJECTS]))
        d["corr_ERD_with_lap"] = float(np.corrcoef(np.array([out[s][k]["ERD"]["est"] for s in SUBJECTS]), lapE)[0, 1])
        summ[k] = d
    json.dump({"per_subject": out, "summary": summ}, open(OUT / "exp_e3_summary.json", "w"), indent=2)
    print(json.dumps(summ, indent=2))


if __name__ == "__main__":
    run()
