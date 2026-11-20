"""Experiment E1: two observed channels, eyes-closed rest (run R02).

For each subject the two-channel model (C3 monopolar + occipital mean) is fitted
by the multivariate Whittle likelihood on 1-21 s. On the ten 4 s segments from
21 s we compare, with the SAME hyperparameters, two observation operators:
    single: condition on C3 only;   two: condition on C3 and O.
Metrics
  * held-out C3: four 12-sample gaps per segment, relative RMSE and 95% coverage;
  * mu: relative width of the 95% posterior band of the instantaneous amplitude,
    and the theoretical ambiguity fraction (Proposition 4 and its multichannel form).
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from eeg_common import SUBJECTS, SEG, FS, sample_xy, amp_if_from_draws
from eeg_twochannel import TwoChannelModel, load_pair

OUT = Path(__file__).parent / "results"
TRAIN = (1.0, 21.0)
SKIP, N_SEG, GAP, N_GAP, EDGE = 21.0, 10, 12, 4, 40


def gaps(rng):
    starts = np.sort(rng.choice(np.arange(EDGE, SEG - EDGE - GAP, GAP * 2), N_GAP, replace=False))
    return np.concatenate([np.arange(s, s + GAP) for s in starts])


def run():
    rng = np.random.default_rng(7)
    rows, fits = [], {}
    for subj in SUBJECTS:
        xc, xo, _ = load_pair(subj, "R02")
        tr = slice(int(TRAIN[0] * FS), int(TRAIN[1] * FS))
        m = TwoChannelModel().fit_whittle(xc[tr], xo[tr], rng=np.random.default_rng(0))
        fits[subj] = m.summary()
        for k in range(N_SEG):
            i0 = int(SKIP * FS) + k * SEG
            if i0 + SEG > len(xc):
                break
            c = xc[i0:i0 + SEG] - xc[i0:i0 + SEG].mean()
            o = xo[i0:i0 + SEG] - xo[i0:i0 + SEG].mean()
            held = gaps(rng)
            obs = np.setdiff1d(np.arange(SEG), held)
            row = dict(subject=subj, segment=k)
            for mode, use_o in (("single", False), ("two", True)):
                m.posterior(c, o, obs, use_o=use_o)
                mean, var = m.predict_c(held)
                err = c[held] - mean
                row[f"{mode}_rmse_rel"] = float(np.sqrt(np.mean(err ** 2)) / c.std())
                row[f"{mode}_cov"] = float(np.mean(np.abs(err) <= 1.96 * np.sqrt(var)))
                m.posterior(c, o, np.arange(SEG), use_o=use_o)
                mxy, cxy = m.mu_xy()
                amp, _ = amp_if_from_draws(sample_xy(mxy, cxy, 300, rng))
                I = slice(EDGE, SEG - EDGE)
                lo, med, hi = np.percentile(amp[I], [2.5, 50, 97.5], axis=1)
                row[f"{mode}_amp_relwidth"] = float(np.median((hi - lo) / np.maximum(med, 1e-9)))
                row[f"{mode}_amp_median"] = float(np.median(med))
            rows.append(row)
        f = fits[subj]
        r = [x for x in rows if x["subject"] == subj]
        print(subj, "amb %.2f->%.2f" % (f["amb_single"], f["amb_two"]),
              "rmse %.2f->%.2f" % (np.median([x["single_rmse_rel"] for x in r]), np.median([x["two_rmse_rel"] for x in r])),
              "cov %.2f/%.2f" % (np.mean([x["single_cov"] for x in r]), np.mean([x["two_cov"] for x in r])),
              "width %.2f->%.2f" % (np.median([x["single_amp_relwidth"] for x in r]), np.median([x["two_amp_relwidth"] for x in r])),
              flush=True)
    keys = ["single_rmse_rel", "two_rmse_rel", "single_cov", "two_cov",
            "single_amp_relwidth", "two_amp_relwidth"]
    summ = {
        "fits": fits,
        "per_subject_median": {s: {k: float(np.median([x[k] for x in rows if x["subject"] == s])) for k in keys}
                               for s in SUBJECTS},
        "overall_median": {k: float(np.median([x[k] for x in rows])) for k in keys},
        "overall_mean_cov": {k: float(np.mean([x[k] for x in rows])) for k in ("single_cov", "two_cov")},
        "frac_segments_two_better_rmse": float(np.mean([x["two_rmse_rel"] < x["single_rmse_rel"] for x in rows])),
        "frac_segments_two_narrower": float(np.mean([x["two_amp_relwidth"] < x["single_amp_relwidth"] for x in rows])),
        "n_segments": len(rows),
    }
    OUT.mkdir(exist_ok=True)
    json.dump(rows, open(OUT / "exp_e1_rows.json", "w"), indent=1)
    json.dump(summ, open(OUT / "exp_e1_summary.json", "w"), indent=2)
    print(json.dumps({k: summ[k] for k in summ if k not in ("fits", "per_subject_median")}, indent=2))


if __name__ == "__main__":
    run()
