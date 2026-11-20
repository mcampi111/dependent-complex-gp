"""Experiment E4: adding channels (Proposition 6), eyes-closed rest (R02).

A three-channel model (monopolar C3, occipital mean O, frontal mean F of Fp1, Fpz,
Fp2) is fitted per subject by the multivariate Whittle likelihood on 1-21 s. With
these hyperparameters fixed, the posterior is computed given four sets of
channels: C3; C3 and O; C3 and F; C3, O and F. On ten 4 s segments from 21 s:
mu ambiguity fraction (theory), held-out C3 (four 12-sample gaps per segment,
relative RMSE and 95% coverage) and relative width of the 95% band of the mu
amplitude. Proposition 6 guarantees that the ambiguity cannot increase as
channels are added; the held-out error and the band width are the empirical check.
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from eeg_common import SUBJECTS, SEG, FS, sample_xy, amp_if_from_draws
from eeg_multichannel import MultiChannelModel, load_channels
from exp_e1_twochannel_rest import gaps, TRAIN, SKIP, N_SEG, EDGE

OUT = Path(__file__).parent / "results"
SETS = {"C3": [], "C3+O": [1], "C3+F": [2], "C3+O+F": [1, 2]}


def run():
    rng = np.random.default_rng(7)
    rows, fits = [], {}
    for subj in SUBJECTS:
        X, _ = load_channels(subj, "R02", refs=("O", "F"))
        tr = slice(int(TRAIN[0] * FS), int(TRAIN[1] * FS))
        m = MultiChannelModel(3).fit_whittle(X[:, tr]).build()
        fits[subj] = dict(mu_hz=float(m.th["mu"]["mu"]), mu_sd=float(m.th["mu"]["sd"]),
                          mu_gain_F=[float(m.th["mu"]["b"][2].real), float(m.th["mu"]["b"][2].imag)],
                          alpha_hz=float(m.th["alpha"]["mu"]),
                          amb={k: m.ambiguity(v) for k, v in SETS.items()})
        for k in range(N_SEG):
            i0 = int(SKIP * FS) + k * SEG
            if i0 + SEG > X.shape[1]:
                break
            Xs = X[:, i0:i0 + SEG] - X[:, i0:i0 + SEG].mean(axis=1, keepdims=True)
            held = gaps(rng)
            obs = np.setdiff1d(np.arange(SEG), held)
            row = dict(subject=subj, segment=k)
            for name, chans in SETS.items():
                m.posterior(Xs, obs, chans)
                mean, var = m.predict_c(held)
                err = Xs[0, held] - mean
                row[f"{name}_rmse_rel"] = float(np.sqrt(np.mean(err ** 2)) / Xs[0].std())
                row[f"{name}_cov"] = float(np.mean(np.abs(err) <= 1.96 * np.sqrt(var)))
                m.posterior(Xs, np.arange(SEG), chans)
                amp, _ = amp_if_from_draws(sample_xy(*m.mu_xy(), 300, rng))
                I = slice(EDGE, SEG - EDGE)
                lo, med, hi = np.percentile(amp[I], [2.5, 50, 97.5], axis=1)
                row[f"{name}_amp_relwidth"] = float(np.median((hi - lo) / np.maximum(med, 1e-9)))
            rows.append(row)
        r = [x for x in rows if x["subject"] == subj]
        print(subj, "amb", " ".join("%s %.2f" % (k, v) for k, v in fits[subj]["amb"].items()), "| rmse",
              " ".join("%.2f" % np.median([x[f"{k}_rmse_rel"] for x in r]) for k in SETS), "| width",
              " ".join("%.2f" % np.median([x[f"{k}_amp_relwidth"] for x in r]) for k in SETS), flush=True)
    summ = {"fits": fits, "sets": list(SETS)}
    for k in SETS:
        summ[k] = dict(amb_median=float(np.median([fits[s]["amb"][k] for s in fits])),
                       rmse_median=float(np.median([x[f"{k}_rmse_rel"] for x in rows])),
                       cov_mean=float(np.mean([x[f"{k}_cov"] for x in rows])),
                       width_median=float(np.median([x[f"{k}_amp_relwidth"] for x in rows])))
    summ["n_subjects_amb_monotone"] = int(sum(
        f["amb"]["C3"] >= f["amb"]["C3+O"] - 1e-9 and f["amb"]["C3+O"] >= f["amb"]["C3+O+F"] - 1e-9
        and f["amb"]["C3+F"] >= f["amb"]["C3+O+F"] - 1e-9 for f in fits.values()))
    summ["frac_seg_rmse_all_lt_C3O"] = float(np.mean([x["C3+O+F_rmse_rel"] < x["C3+O_rmse_rel"] for x in rows]))
    summ["frac_seg_rmse_all_lt_C3"] = float(np.mean([x["C3+O+F_rmse_rel"] < x["C3_rmse_rel"] for x in rows]))
    summ["frac_seg_width_all_lt_C3O"] = float(np.mean([x["C3+O+F_amp_relwidth"] < x["C3+O_amp_relwidth"] for x in rows]))
    json.dump(rows, open(OUT / "exp_e4_rows.json", "w"), indent=1)
    json.dump(summ, open(OUT / "exp_e4_summary.json", "w"), indent=2)
    print(json.dumps({k: v for k, v in summ.items() if k != "fits"}, indent=2))


if __name__ == "__main__":
    run()
