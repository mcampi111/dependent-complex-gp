"""Prior sensitivity (E2 and E3) and hyperparameter propagation (E3).

Part ERD (python exp_h_sensitivity.py ERD):
  for each subject, the two-channel ERD posterior (C3 and O, flat prior on mu power) under
  * prior variants of the mu component: baseline (centre 7-13.5 Hz, sd 0.5-1.5 Hz),
    wide_centre (6-15 Hz), narrow_sd (sd 0.25-1.5 Hz), broad_sd (sd 0.5-3 Hz);
  * hyperparameter propagation: the hyperparameters are refitted on the rest blocks of each
    run separately (three fits), the ERD posterior is computed under each fit, and the three
    posteriors are mixed with equal weights. The spread between fits is a resampling
    estimate of the hyperparameter uncertainty that the plug-in posterior ignores.
Part E2 (python exp_h_sensitivity.py E2):
  two-channel GP amplitude and frequency error and coverage under the same mu prior variants
  (E2 baseline: centre 7-13.5 Hz, sd 0.05-1.5 Hz; variants wide_centre 6-15 Hz,
  broad_sd 0.05-3 Hz, floor_sd 0.5-1.5 Hz). The signal random stream of exp_e2 is replayed.
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from eeg_common import SUBJECTS, SEG, FS, sample_xy, amp_if_from_draws
from eeg_twochannel import TwoChannelModel, load_pair

OUT = Path(__file__).parent / "results"


def grid_post(ll_sum, grid):
    lp = ll_sum + grid
    w = np.exp(lp - lp.max())
    return w / w.sum()


def erd_draws(ll, cls, grid, rng, n=20000):
    w = {c: grid_post(ll[cls == c].sum(0), grid) for c in ("T0", "T2")}
    return np.exp(rng.choice(grid, n, p=w["T2"]) - rng.choice(grid, n, p=w["T0"])) - 1


def summ(d):
    return dict(est=float(np.median(d)), ci=[float(q) for q in np.percentile(d, [2.5, 97.5])])


def _rest_blocks(runs):
    out = []
    for xc, xo, ann in runs:
        c_, o_ = [], []
        for on, d in zip(ann.onset, ann.description):
            i0 = int(round(on * FS))
            if d == "T0" and i0 + SEG <= len(xc):
                c_.append(xc[i0:i0 + SEG] - xc[i0:i0 + SEG].mean())
                o_.append(xo[i0:i0 + SEG] - xo[i0:i0 + SEG].mean())
        out.append((c_, o_))
    return out


def run_erd():
    import exp_e3_erd as E3
    variants = {"baseline": (7.0, 13.5, 0.5, 1.5), "wide_centre": (6.0, 15.0, 0.5, 1.5),
                "narrow_sd": (7.0, 13.5, 0.25, 1.5), "broad_sd": (7.0, 13.5, 0.5, 3.0)}
    rng = np.random.default_rng(23)
    res = {}
    for subj in SUBJECTS:
        runs = [E3.load_pair(subj, r) for r in E3.RUNS]
        rest = _rest_blocks(runs)
        blocks, cls = [], []
        for xc, xo, ann in runs:
            for on, desc in zip(ann.onset, ann.description):
                i0 = int(round(on * FS))
                if i0 + SEG > len(xc):
                    continue
                sl = slice(i0, i0 + SEG)
                blocks.append((xc[sl] - xc[sl].mean(), xo[sl] - xo[sl].mean()))
                cls.append(desc)
        cls = np.array(cls)
        allc = np.concatenate([np.concatenate(c) for c, _ in rest])
        allo = np.concatenate([np.concatenate(o) for _, o in rest])

        def ll_for(m):
            out = []
            for c, o in blocks:
                grid, l_ = m.mu_logscale(c, o, use_o=True)
                out.append(l_)
            return grid, np.array(out)

        r = {}
        for name, mb in variants.items():
            m = TwoChannelModel(mu_bounds=mb).fit_whittle(allc, allo, rng=np.random.default_rng(0))
            grid, L = ll_for(m)
            r[name] = summ(erd_draws(L, cls, grid, rng))
            r[name]["mu_hz"] = float(m.th["mu"]["mu"])
            r[name]["mu_sd"] = float(m.th["mu"]["sd"])
        mix = []
        r["per_run_fit"] = []
        for c_, o_ in rest:
            m = TwoChannelModel(mu_bounds=variants["baseline"]).fit_whittle(
                np.concatenate(c_), np.concatenate(o_), rng=np.random.default_rng(0))
            grid, L = ll_for(m)
            d = erd_draws(L, cls, grid, rng, n=20000)
            mix.append(d)
            s = summ(d)
            s["mu_hz"] = float(m.th["mu"]["mu"])
            r["per_run_fit"].append(s)
        r["propagated"] = summ(np.concatenate(mix))
        res[subj] = r
        print(subj, " ".join("%s %.2f [%.2f,%.2f]" % (k, r[k]["est"], *r[k]["ci"])
                             for k in list(variants) + ["propagated"]), flush=True)
    S = {}
    for k in list(variants) + ["propagated"]:
        S[k] = dict(n_ci_below_0=int(sum(res[s][k]["ci"][1] < 0 for s in res)),
                    median_est=float(np.median([res[s][k]["est"] for s in res])),
                    median_width=float(np.median([np.diff(res[s][k]["ci"])[0] for s in res])))
    S["max_abs_change_est_vs_baseline"] = {k: float(max(abs(res[s][k]["est"] - res[s]["baseline"]["est"]) for s in res))
                                           for k in variants if k != "baseline"}
    S["median_abs_change_est_vs_baseline"] = {k: float(np.median([abs(res[s][k]["est"] - res[s]["baseline"]["est"]) for s in res]))
                                              for k in variants if k != "baseline"}
    S["width_ratio_propagated_vs_baseline_median"] = float(np.median(
        [np.diff(res[s]["propagated"]["ci"])[0] / np.diff(res[s]["baseline"]["ci"])[0] for s in res]))
    json.dump(dict(per_subject=res, summary=S), open(OUT / "exp_h_erd.json", "w"), indent=1)
    print(json.dumps(S, indent=1))


def run_e2():
    from scipy.signal import hilbert
    from exp_e2_twochannel_injected import injected, bandpass, LTRS, TRAIN, SKIP, N_SEG, EDGE, metrics
    variants = {"wide_centre": (6.0, 15.0, 0.05, 1.5), "broad_sd": (7.0, 13.5, 0.05, 3.0),
                "floor_sd": (7.0, 13.5, 0.5, 1.5)}
    e1 = json.load(open(OUT / "exp_e1_summary.json"))["fits"]
    ref = json.load(open(OUT / "exp_e2_rows.json"))
    rng = np.random.default_rng(43)
    drng = np.random.default_rng(4344)
    rows = []
    for subj in SUBJECTS:
        xc, xo, _ = load_pair(subj, "R02")
        n = len(xc)
        f_alpha = e1[subj]["alpha_hz"]
        phi = np.radians(e1[subj]["gain_phase_deg"])
        f0 = min(f_alpha + 0.5, 13.0)
        eta = bandpass(xc, 7.0, 14.0, "bandstop")
        leak_unit = np.cos(phi) * xo + np.sin(phi) * np.imag(hilbert(xo))
        for ltr in LTRS:
            T, a, finst = injected(n, f0, rng)
            p_band = bandpass(xc, 7.0, 14.0).var()
            sT = np.sqrt(p_band / (1 + ltr) / bandpass(T, 7.0, 14.0).var())
            T, a = T * sT, a * sT
            p_leak = bandpass(leak_unit, 7.0, 14.0).var()
            c = np.sqrt(ltr * p_band / (1 + ltr) / p_leak)
            x = T + c * leak_unit + eta
            tr = slice(int(TRAIN[0] * FS), int(TRAIN[1] * FS))
            models = {k: TwoChannelModel(mu_bounds=mb).fit_whittle(x[tr], xo[tr], rng=np.random.default_rng(0))
                      for k, mb in variants.items()}
            for k in range(N_SEG):
                s0 = int(SKIP * FS) + k * SEG
                if s0 + SEG > n:
                    break
                for _ in range(3):
                    rng.standard_normal((2 * SEG, 400))
                sl = slice(s0, s0 + SEG)
                cs, os_ = x[sl] - x[sl].mean(), xo[sl] - xo[sl].mean()
                I = slice(EDGE, SEG - EDGE)
                a_t, f_t = a[sl][I], finst[sl][I]
                row = dict(subject=subj, ltr=ltr, segment=k)
                rr = [q for q in ref if q["subject"] == subj and q["ltr"] == ltr and q["segment"] == k][0]
                row.update(baseline_amp_err=rr["two_amp_err"], baseline_if_err=rr["two_if_err"],
                           baseline_amp_cov=rr["two_amp_cov"])
                for name, m in models.items():
                    m.posterior(cs, os_, np.arange(SEG), use_o=True)
                    A, F = amp_if_from_draws(sample_xy(*m.mu_xy(), 400, drng))
                    alo, amed, ahi = [q[I] for q in np.percentile(A, [2.5, 50, 97.5], axis=1)]
                    fmed = np.percentile(F, 50, axis=1)[I]
                    row[f"{name}_amp_err"], row[f"{name}_if_err"] = metrics(amed, fmed, a_t, f_t)
                    row[f"{name}_amp_cov"] = float(np.mean((a_t >= alo) & (a_t <= ahi)))
                rows.append(row)
            r = [q for q in rows if q["subject"] == subj and q["ltr"] == ltr]
            print(subj, ltr, " ".join("%s %.3f/%.2f" % (nm, np.median([q[f"{nm}_amp_err"] for q in r]),
                                                         np.mean([q[f"{nm}_amp_cov"] for q in r]))
                                      for nm in ["baseline"] + list(variants)), flush=True)
    S = {}
    for ltr in LTRS:
        r = [q for q in rows if q["ltr"] == ltr]
        S[f"LTR_{ltr:g}"] = {nm: dict(amp_err_median=float(np.median([q[f"{nm}_amp_err"] for q in r])),
                                      if_err_median=float(np.median([q[f"{nm}_if_err"] for q in r])),
                                      amp_cov_mean=float(np.mean([q[f"{nm}_amp_cov"] for q in r])))
                             for nm in ["baseline"] + list(variants)}
    json.dump(rows, open(OUT / "exp_h_e2_rows.json", "w"), indent=1)
    json.dump(S, open(OUT / "exp_h_e2_summary.json", "w"), indent=1)
    print(json.dumps(S, indent=1))


if __name__ == "__main__":
    {"ERD": run_erd, "E2": run_e2}[sys.argv[1]]()
