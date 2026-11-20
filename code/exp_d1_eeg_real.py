"""Experiment D1: resting EEG at C3, decomposition and held-out predictive check.

For each subject, the hyperparameters of a background + mu + beta model are
estimated from the Welch spectrum of the first 20 s (Whittle likelihood). The
following six 4 s segments are used for evaluation only: in each, four gaps of
12 samples (0.15 s, 15% of the segment) are held out and predicted from the
remaining samples. We report coverage of the held-out samples by the 95%
predictive interval, the fitted mu frequency, the fraction of mu power left
undetermined by the observed sum (Proposition 4), and the relative width of
the 95% band of the mu instantaneous amplitude.
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from eeg_common import (SUBJECTS, SEG, FS, SMModel, load_c3_laplacian, segments,
                        sample_xy, amp_if_from_draws, ambiguity_fraction)

OUT = Path(__file__).parent / "results"
N_SEG = 6
NAMES = ["background", "mu", "beta"]
EDGE = 40


def gaps(rng):
    idx = np.zeros(SEG, bool)
    starts = rng.choice(np.arange(EDGE, SEG - EDGE - 12, 12), size=4, replace=False)
    for s in starts:
        idx[s:s + 12] = True
    return idx


def run():
    rng = np.random.default_rng(31)
    rows, fits, examples = [], {}, {}
    for subj in SUBJECTS:
        x_all = load_c3_laplacian(subj)
        model = SMModel(NAMES).fit_whittle(x_all[:int(20 * FS)], rng=rng)
        fits[subj] = {"freq": model.fit_freq.tolist(), "psd": model.fit_psd.tolist(),
                      "model": model.fit_model.tolist(),
                      "comps": [list(map(float, c)) for c in model.comps],
                      "noise": float(model.noise)}
        for k, x in enumerate(segments(x_all, N_SEG, skip=21.0)):
            held = gaps(rng)
            obs = np.where(~held)[0]
            hid = np.where(held)[0]
            m = model.posterior(x, obs)
            mean, var = m.predict_x(hid, obs)
            z = np.abs(x[hid] - mean) / np.sqrt(var)
            cover = float((z <= 1.96).mean())
            mxy, cxy = m.component_xy("mu", obs)
            amp, _ = amp_if_from_draws(sample_xy(mxy, cxy, 300, rng))
            lo, med, hi = np.percentile(amp, [2.5, 50, 97.5], axis=1)
            I = slice(EDGE, SEG - EDGE)
            if k == 0:
                examples[subj] = {"x": x.tolist(), "held": held.tolist(), "pred_mean": mean.tolist(),
                                  "pred_sd": np.sqrt(var).tolist(), "amp_lo": lo.tolist(),
                                  "amp_med": med.tolist(), "amp_hi": hi.tolist(),
                                  "mu_mean": mxy[:SEG].tolist()}
            mu_c = m.comps[NAMES.index("mu")]
            rows.append({
                "subject": subj, "segment": k,
                "heldout_coverage": cover,
                "heldout_rmse_rel": float(np.sqrt(((x[hid] - mean) ** 2).mean()) / x[obs].std()),
                "mu_freq_hz": float(mu_c[0]), "mu_sd_hz": float(mu_c[1]),
                "mu_power_share": float(mu_c[2] / sum(c[2] for c in m.comps)),
                "mu_ambiguity_fraction": ambiguity_fraction(m.comps, m.noise, "mu", NAMES),
                "mu_amp_relwidth": float((hi - lo)[I].mean() / med[I].mean()),
            })
        r = [q for q in rows if q["subject"] == subj]
        print(subj, "cov %.3f" % np.mean([q["heldout_coverage"] for q in r]),
              "mu %.2f Hz" % np.median([q["mu_freq_hz"] for q in r]),
              "amb %.2f" % np.median([q["mu_ambiguity_fraction"] for q in r]), flush=True)
    (OUT / "exp_d1_rows.json").write_text(json.dumps(rows, indent=1))
    (OUT / "exp_d1_fits.json").write_text(json.dumps(fits))
    (OUT / "exp_d1_examples.json").write_text(json.dumps(examples))
    keys = ["heldout_coverage", "heldout_rmse_rel", "mu_freq_hz", "mu_sd_hz",
            "mu_power_share", "mu_ambiguity_fraction", "mu_amp_relwidth"]
    per_subj = {s: {k: float(np.median([q[k] for q in rows if q["subject"] == s]))
                    for k in keys} for s in SUBJECTS}
    summary = {"overall_mean_heldout_coverage": float(np.mean([q["heldout_coverage"] for q in rows])),
               "overall_median": {k: float(np.median([q[k] for q in rows])) for k in keys},
               "corr_ambiguity_vs_amp_relwidth": float(np.corrcoef(
                   [q["mu_ambiguity_fraction"] for q in rows],
                   [q["mu_amp_relwidth"] for q in rows])[0, 1]),
               "per_subject_median": per_subj}
    (OUT / "exp_d1_summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    run()
