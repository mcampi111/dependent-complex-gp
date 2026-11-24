"""Item 27: synchrosqueezing (SST) and the probabilistic filter bank (PFB) on Experiments B, C and E2.

The random streams of exp_b_two_tones.py, exp_c_bedrosian.py and exp_e2_twochannel_injected.py
are replayed, so every baseline sees exactly the signals behind the published GP numbers; the
GP figures are read from the stored results and compared cell by cell.

Usage: python exp_g_baselines.py B|C|E2
"""
import json
import sys
from pathlib import Path

import numpy as np
from scipy.signal import hilbert

sys.path.insert(0, str(Path(__file__).parent))
from baselines import sst_modes, pfb_fit, pfb_posterior, draws, amp_if

OUT = Path(__file__).parent / "results"


# ------------------------------------------------------------------ Experiment B
def _gp_random_starts(x, N, n_init=8):
    """Number of random starts drawn by exp_b_two_tones.fit_gp (to replay its rng use)."""
    P = np.abs(np.fft.rfft(x * np.hanning(N), n=8 * N)) ** 2
    loc = [k for k in range(1, len(P) - 1) if P[k] >= P[k - 1] and P[k] >= P[k + 1]]
    npk = min(len(loc), 3)
    n_det = (1 if npk >= 2 else 0) + (1 if npk >= 3 else 0) + 2
    return max(n_init - n_det, 0), P, loc


def pfb_starts(x, N, P, loc):
    fgrid = np.fft.rfftfreq(8 * N)
    loc = sorted(loc, key=lambda k: -P[k])[:3]
    pk = [float(np.clip(fgrid[k], 0.002, 0.45)) for k in loc]
    st = []
    if len(pk) >= 2:
        st.append([pk[0], pk[1]])
    if len(pk) >= 3:
        st.append([pk[0], pk[2]])
    st.append([pk[0] + 0.5 / N, max(pk[0] - 0.5 / N, 0.002)])
    st.append([pk[0] + 1.0 / N, max(pk[0] - 1.0 / N, 0.002)])
    return st


def run_b():
    N, F1, NOISE_SD = 400, 0.08, 0.02
    I = slice(50, N - 50)
    ratios = np.round(np.linspace(0.15, 0.95, 17), 3)
    log_amps = np.round(np.linspace(-1.0, 1.0, 9), 3)
    ref = np.load(OUT / "exp_b_results.npz")
    rng = np.random.default_rng(7)
    t = np.arange(N)
    res = {k: np.zeros((len(log_amps), len(ratios))) for k in
           ("sst_err", "pfb_err", "pfb_sd", "pfb_cover")}
    for i, la in enumerate(log_amps):
        a = 10 ** la
        for j, f in enumerate(ratios):
            phi = rng.uniform(0, 2 * np.pi)
            c1 = np.cos(2 * np.pi * F1 * t + rng.uniform(0, 2 * np.pi))
            c2 = a * np.cos(2 * np.pi * f * F1 * t + phi)
            x = c1 + c2 + NOISE_SD * rng.standard_normal(N)
            nr, P, loc = _gp_random_starts(x, N)
            for _ in range(nr):
                rng.uniform(0.004, 0.2, 2)
            rms = np.sqrt((c1[I] ** 2).mean())
            modes = sst_modes(x, n_ridges=2)
            # the mode whose mean ridge frequency is closest to the high tone
            m = min(modes, key=lambda q: abs(np.mean(q[2]) - F1))
            res["sst_err"][i, j] = np.sqrt(((m[0] - c1)[I] ** 2).mean()) / rms
            best = None
            for st in pfb_starts(x, N, P, loc):
                p = pfb_fit(x, st, lams=(0.99,))
                from baselines import _nll
                logit = lambda u: np.log(u / (1 - u))
                val = _nll(np.concatenate([logit(np.clip(p[0] / 0.5, 1e-6, 1 - 1e-6)), logit(p[1]),
                                           np.log(p[2]), [np.log(p[3])]]), x, 2, 0.5)
                if best is None or val < best[0]:
                    best = (val, p)
            p = best[1]
            hi = int(np.argmax(p[0]))
            mean, cov = pfb_posterior(x, p, hi)
            e = (mean[:N] - c1)[I]
            sd = np.sqrt(np.clip(np.diag(cov)[:N], 0, None))[I]
            res["pfb_err"][i, j] = np.sqrt((e ** 2).mean()) / rms
            res["pfb_sd"][i, j] = np.sqrt((sd ** 2).mean()) / rms
            res["pfb_cover"][i, j] = float((np.abs(e) <= 1.96 * sd).mean())
        print(f"B row {i + 1}/9", flush=True)
    np.savez(OUT / "exp_g_b.npz", ratios=ratios, log_amps=log_amps, **res)
    summ = {}
    for name, sel in [("f<=0.5", ratios <= 0.5), ("0.5<f<0.8", (ratios > 0.5) & (ratios < 0.8)),
                      ("f>=0.8", ratios >= 0.8), ("all", ratios > 0)]:
        d = {k: float(np.median(v[:, sel])) for k, v in res.items()}
        d["pfb_cover_mean"] = float(res["pfb_cover"][:, sel].mean())
        d["gp_err"] = float(np.median(ref["gp_err"][:, sel]))
        d["emd_err"] = float(np.median(ref["emd_err"][:, sel]))
        d["gp_cover_mean"] = float(ref["gp_cover"][:, sel].mean())
        d["frac_gp_better_than_sst"] = float(np.mean(ref["gp_err"][:, sel] < res["sst_err"][:, sel]))
        d["frac_gp_better_than_pfb"] = float(np.mean(ref["gp_err"][:, sel] < res["pfb_err"][:, sel]))
        summ[name] = d
    json.dump(summ, open(OUT / "exp_g_b_summary.json", "w"), indent=1)
    print(json.dumps(summ, indent=1))


# ------------------------------------------------------------------ Experiment C
def run_c():
    from exp_c_bedrosian import envelope, N, F0, NOISE_SD, R, INTERIOR as I, BRATIOS, KAPPAS
    ref = np.load(OUT / "exp_c_results.npz")
    rng = np.random.default_rng(11)
    brng = np.random.default_rng(1011)
    t = np.arange(N)
    res = {k: np.zeros((len(BRATIOS), R)) for k in
           ("check_hilbert", "sst_err", "pfb_err", "pfb_cover", "pfb_width")}
    for i, br in enumerate(BRATIOS):
        for r in range(R):
            a = envelope(br * F0, rng)
            x = a * np.cos(2 * np.pi * F0 * t + rng.uniform(0, 2 * np.pi))
            x = x + NOISE_SD * rng.standard_normal(N)
            for _ in KAPPAS:
                rng.standard_normal((2 * N, 300))
            arms = np.sqrt((a[I] ** 2).mean())
            res["check_hilbert"][i, r] = np.sqrt(((np.abs(hilbert(x)) - a)[I] ** 2).mean()) / arms
            m = sst_modes(x, n_ridges=1)[0]
            res["sst_err"][i, r] = np.sqrt(((m[1] - a)[I] ** 2).mean()) / arms
            p = pfb_fit(x, [F0])
            mean, cov = pfb_posterior(x, p, 0)
            A, _ = amp_if(draws(mean, cov, 300, brng))
            lo, med, hi = np.percentile(A, [2.5, 50, 97.5], axis=1)
            res["pfb_err"][i, r] = np.sqrt(((med - a)[I] ** 2).mean()) / arms
            res["pfb_cover"][i, r] = ((a[I] >= lo[I]) & (a[I] <= hi[I])).mean()
            res["pfb_width"][i, r] = (hi - lo)[I].mean() / arms
        print(f"C B/f0={br}", flush=True)
    assert np.allclose(res["check_hilbert"], ref["hilbert_err"]), "replay mismatch"
    np.savez(OUT / "exp_g_c.npz", bratios=BRATIOS, **res)
    summ = {}
    for i, br in enumerate(BRATIOS):
        summ[f"B/f0={br}"] = dict(
            hilbert_err=float(np.median(ref["hilbert_err"][i])),
            sst_err=float(np.median(res["sst_err"][i])),
            pfb_err=float(np.median(res["pfb_err"][i])),
            pfb_cover=float(res["pfb_cover"][i].mean()),
            pfb_cover_se=float(res["pfb_cover"][i].std(ddof=1) / np.sqrt(R)),
            pfb_width=float(np.median(res["pfb_width"][i])),
            gp_err_k0=float(np.median(ref["gp_err_k0.0"][i])),
            gp_err_k005=float(np.median(ref["gp_err_k0.05"][i])),
            gp_cover_k0=float(ref["gp_cover_k0.0"][i].mean()),
            gp_cover_k005=float(ref["gp_cover_k0.05"][i].mean()),
            gp_width_k005=float(np.median(ref["gp_width_k0.05"][i])))
    json.dump(summ, open(OUT / "exp_g_c_summary.json", "w"), indent=1)
    print(json.dumps(summ, indent=1))


# ------------------------------------------------------------------ Experiment E2
def run_e2():
    from exp_e2_twochannel_injected import injected, bandpass, LTRS, TRAIN, SKIP, N_SEG, EDGE, metrics
    from eeg_common import SUBJECTS, SEG, FS
    from eeg_twochannel import load_pair
    e1 = json.load(open(OUT / "exp_e1_summary.json"))["fits"]
    ex = json.load(open(OUT / "exp_e2_example.json"))
    ref_rows = json.load(open(OUT / "exp_e2_rows.json"))
    rng = np.random.default_rng(43)
    brng = np.random.default_rng(4343)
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
        for ltr in LTRS:
            T, a, finst = injected(n, f0, rng)
            p_band = bandpass(xc, 7.0, 14.0).var()
            sT = np.sqrt(p_band / (1 + ltr) / bandpass(T, 7.0, 14.0).var())
            T, a = T * sT, a * sT
            p_leak = bandpass(leak_unit, 7.0, 14.0).var()
            c = np.sqrt(ltr * p_band / (1 + ltr) / p_leak)
            x = T + c * leak_unit + eta
            # PFB fitted on two 8 s chunks of the training stretch (same band knowledge as the GP)
            i0 = int(TRAIN[0] * FS)
            chunks = [x[i0 + k * 640:i0 + (k + 1) * 640] for k in range(2)]
            chunks = [ch - ch.mean() for ch in chunks]
            cen = [1.0 / FS, f0 / FS, 20.0 / FS]
            bnds = [(0.0005, 4.0 / FS), (lo / FS, hi / FS), (14.0 / FS, 30.0 / FS)]
            from baselines import _nll
            import baselines as B
            from scipy.optimize import minimize
            logit = lambda u: np.log(u / (1 - u))

            def tot(pv):
                return sum(_nll(pv, ch, 3, 0.5) for ch in chunks)
            best = None
            for l0 in (0.97, 0.9, 0.995):
                p0 = np.concatenate([logit(np.array(cen) / 0.5), np.full(3, logit(l0)),
                                     np.log(np.full(3, chunks[0].var() / 3)), [np.log(0.01 * chunks[0].var())]])
                bounds = [tuple(logit(np.array(b) / 0.5)) for b in bnds]
                bounds += [(logit(0.5), logit(0.9995))] * 3 + [(-12, 8)] * 3 + [(-16, 4)]
                rr = minimize(tot, p0, method="L-BFGS-B", bounds=bounds, options={"maxiter": 300})
                if best is None or rr.fun < best.fun:
                    best = rr
            pfb = B._unpack(best.x, 3, 0.5)
            for k in range(N_SEG):
                s0 = int(SKIP * FS) + k * SEG
                if s0 + SEG > n:
                    break
                for _ in range(3):
                    rng.standard_normal((2 * SEG, 400))
                sl = slice(s0, s0 + SEG)
                cs = x[sl] - x[sl].mean()
                I = slice(EDGE, SEG - EDGE)
                a_t, f_t = a[sl][I], finst[sl][I]
                if subj == "S004" and ltr == 4.0 and k == 1:
                    assert np.allclose(a_t, ex["a"]), "replay mismatch"
                row = dict(subject=subj, ltr=ltr, segment=k)
                md = sst_modes(cs, fs=FS, n_ridges=1, band=(lo, hi))[0]
                row["sst_amp_err"], row["sst_if_err"] = metrics(md[1][I], md[2][I], a_t, f_t)
                mean, cov = pfb_posterior(cs, pfb, 1)
                A, F = amp_if(draws(mean, cov, 400, brng), fs=FS)
                alo, amed, ahi = [q[I] for q in np.percentile(A, [2.5, 50, 97.5], axis=1)]
                flo, fmed, fhi = [q[I] for q in np.percentile(F, [2.5, 50, 97.5], axis=1)]
                row["pfb_amp_err"], row["pfb_if_err"] = metrics(amed, fmed, a_t, f_t)
                row["pfb_amp_cov"] = float(np.mean((a_t >= alo) & (a_t <= ahi)))
                row["pfb_if_cov"] = float(np.mean((f_t >= flo) & (f_t <= fhi)))
                row["pfb_amp_relwidth"] = float(np.median((ahi - alo) / np.maximum(amed, 1e-9)))
                rr_ = [q for q in ref_rows if q["subject"] == subj and q["ltr"] == ltr and q["segment"] == k][0]
                for key in ("two_amp_err", "two_if_err", "two_amp_cov", "single_amp_err", "single_if_err",
                            "single_amp_cov", "reg_amp_err", "reg_if_err"):
                    row[key] = rr_[key]
                rows.append(row)
            r = [q for q in rows if q["subject"] == subj and q["ltr"] == ltr]
            print(subj, ltr, "sst %.2f/%.2f pfb %.2f/%.2f cov %.2f | two %.2f/%.2f" % (
                np.median([q["sst_amp_err"] for q in r]), np.median([q["sst_if_err"] for q in r]),
                np.median([q["pfb_amp_err"] for q in r]), np.median([q["pfb_if_err"] for q in r]),
                np.mean([q["pfb_amp_cov"] for q in r]),
                np.median([q["two_amp_err"] for q in r]), np.median([q["two_if_err"] for q in r])), flush=True)
    summ = {}
    for ltr in LTRS:
        r = [q for q in rows if q["ltr"] == ltr]
        d = {}
        for mname in ("sst", "pfb", "two", "single", "reg"):
            d[mname] = dict(amp_err_median=float(np.median([q[f"{mname}_amp_err"] for q in r])),
                            if_err_median=float(np.median([q[f"{mname}_if_err"] for q in r])))
        per = [np.mean([q["pfb_amp_cov"] for q in r if q["subject"] == s]) for s in SUBJECTS]
        d["pfb"].update(amp_cov_mean=float(np.mean(per)), amp_cov_se=float(np.std(per, ddof=1) / np.sqrt(len(per))),
                        if_cov_mean=float(np.mean([q["pfb_if_cov"] for q in r])),
                        amp_relwidth_median=float(np.median([q["pfb_amp_relwidth"] for q in r])))
        for mname in ("sst", "pfb"):
            d[f"frac_two_better_amp_vs_{mname}"] = float(np.mean([q["two_amp_err"] < q[f"{mname}_amp_err"] for q in r]))
            d[f"frac_two_better_if_vs_{mname}"] = float(np.mean([q["two_if_err"] < q[f"{mname}_if_err"] for q in r]))
        summ[f"LTR_{ltr:g}"] = d
    json.dump(rows, open(OUT / "exp_g_e2_rows.json", "w"), indent=1)
    json.dump(summ, open(OUT / "exp_g_e2_summary.json", "w"), indent=1)
    print(json.dumps(summ, indent=1))


if __name__ == "__main__":
    {"B": run_b, "C": run_c, "E2": run_e2}[sys.argv[1]]()
