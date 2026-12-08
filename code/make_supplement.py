"""Write the Supplementary Material (LaTeX) from the stored results."""
import json
from pathlib import Path

import numpy as np

R = Path(__file__).resolve().parent / "results"
import sys
OUT = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parent.parent / "paper" / "supplementary.tex"
J = lambda f: json.load(open(R / f))
f2 = lambda v: f"{v:.2f}"
f3 = lambda v: f"{v:.3f}"
pct = lambda v: f"{100 * v:.0f}\\%"
ci = lambda c: f"[{c[0]:.2f}, {c[1]:.2f}]"


def table(caption, label, cols, rows, align=None):
    align = align or "l" + "c" * (len(cols) - 1)
    out = ["\\begin{table}[!t]", "\\centering", f"\\caption{{{caption}}}", f"\\label{{{label}}}",
           "\\footnotesize", f"\\begin{{tabular}}{{{align}}}", "\\hline", " & ".join(cols) + "\\\\", "\\hline"]
    out += [" & ".join(r) + "\\\\" for r in rows]
    out += ["\\hline", "\\end{tabular}", "\\end{table}", ""]
    return "\n".join(out)


def wide_table(caption, label, cols, rows, align=None):
    t = table(caption, label, cols, rows, align)
    return t.replace("\\begin{table}[!t]", "\\begin{table*}[!t]").replace("\\end{table}", "\\end{table*}")


S = []
S.append(r"""\documentclass[journal]{IEEEtran}
\usepackage{amsmath,amssymb}
\usepackage{url}
\renewcommand{\thesection}{S\arabic{section}}
\renewcommand{\thetable}{S\arabic{table}}
\renewcommand{\theequation}{S\arabic{equation}}
\newcommand{\sgn}{\operatorname{sgn}}
\begin{document}
\title{Supplementary Material for ``Mode Mixing as Posterior Uncertainty: Dependent Complex Gaussian Processes for Instantaneous Amplitude and Frequency''}
\author{Marta~Campi, Dorota~Toczydlowska, Isaiah~T.~Katz, and~Gareth~W.~Peters}
\maketitle

This document reports the additional analyses referred to in the main text as Sections S1 to S6. Every number is produced by the scripts of the repository \url{https://github.com/mcampi111/dependent-complex-gp} (files \texttt{exp\_g\_baselines.py}, \texttt{exp\_h\_sensitivity.py}, \texttt{exp\_e2\_robust.py}, \texttt{exp\_e3\_bootstrap.py} and \texttt{mc\_standard\_errors.py}). The random streams of the main experiments are replayed, so the baselines are evaluated on exactly the realisations behind the results of the main text.
""")

# ------------------------------------------------------------------ S1
gb, gc, ge = J("exp_g_b_summary.json"), J("exp_g_c_summary.json"), J("exp_g_e2_summary.json")
S.append(r"""\section{Synchrosqueezing and the probabilistic filter bank}
\emph{Synchrosqueezing (SST).} We use the synchrosqueezed short-time Fourier transform of the \texttt{ssqueezepy} package with its default window. Ridges are extracted from $|T_x|$ with a smoothness penalty (one ridge in Experiments C and E2, two in Experiment B); each mode is reconstructed by inverting the transform over $\pm4$ frequency bins around its ridge. The instantaneous amplitude is the modulus of the analytic signal of the mode and the instantaneous frequency is the ridge frequency. In Experiment E2 the transform is restricted to the band used by band-pass filtering, so that SST has the same band knowledge as the other methods. SST returns point estimates only.

\emph{Probabilistic filter bank (PFB).} Following \cite{TurnerSahani2014}, each component is the real part of a circular complex autoregressive process $z_t=\lambda e^{i\omega_0}z_{t-1}+\epsilon_t$, and the observation is the sum of the real parts plus white noise. The real part has covariance $v\lambda^{|\tau|}\cos(\omega_0\tau)$ and the imaginary part has cross-covariance $\mathbb{E}[y_tx_s]=v\lambda^{|t-s|}\sin(\omega_0(t-s))$. The hyperparameters $(\omega_0,\lambda,v)$ of each channel and the noise variance are estimated by maximum likelihood with the same starting values as the GP (Experiment B: two channels; C: one channel; E2: background, alpha band and beta channels on $C_3^*$, with the alpha channel constrained to the band of the target and the likelihood computed on two 8\,s stretches of the training data). The posterior of $(x_m,y_m)$ is computed by dense Gaussian conditioning, which gives the same result as the Kalman smoother; amplitude and frequency bands come from 300 (C) or 400 (E2) posterior draws.

\emph{The PFB within the completion family.} Let $S_z(\omega)$ be the spectral density of one complex channel, a Lorentzian centred at $\omega_0$ with mass at negative frequencies. With $a=S_z(\omega)$ and $b=S_z(-\omega)$, the real part has $S_X=(a+b)/4$ and the cross-spectrum is $S_{YX}=-i(a-b)/4$, which is the form of Definition~1 with
\begin{equation}
\rho(\omega)=\sgn(\omega)\,\frac{a-b}{a+b},\qquad S_\varepsilon\equiv0,
\end{equation}
and conditional variance density of the quadrature $S_X(1-\rho^2)=ab/(a+b)$. The PFB is therefore circular but not analytic in expectation: it has quadrature uncertainty given $X$, consistent with Corollary~1, but the amount is fixed by the overlap of the Lorentzian with its mirror image, so it is tied to the spectral width of the component. In the completion of the main text the residual $S_\varepsilon$ sets this amount separately from the spectrum. This explains the pattern of Table~\ref{tab:g_c}: the PFB bands are narrow and cover the envelope while Bedrosian's condition holds, and lose coverage as the envelope bandwidth grows, more slowly than the GP with $\kappa=0$.
""")
rows = []
for k, lab in (("f<=0.5", "$f\\le0.5$"), ("0.5<f<0.8", "$0.5<f<0.8$"), ("f>=0.8", "$f\\ge0.8$"), ("all", "all")):
    v = gb[k]
    rows.append([lab, f3(v["emd_err"]), f3(v["sst_err"]), f3(v["pfb_err"]), f3(v["gp_err"]),
                 f2(v["pfb_cover_mean"]), f2(v["gp_cover_mean"]), pct(v["frac_gp_better_than_pfb"])])
S.append(wide_table("Experiment B, two tones: median relative error of the high-frequency tone for EMD, SST, PFB and the GP; mean coverage of the 95\\% bands; share of cells where the GP error is below the PFB error. The GP error is below the SST error in every cell.",
               "tab:g_b", ["ratio", "EMD", "SST", "PFB", "GP", "cov.\\ PFB", "cov.\\ GP", "GP$<$PFB"], rows))
rows = []
for k, v in gc.items():
    rows.append([k.split("=")[1], f3(v["hilbert_err"]), f3(v["sst_err"]), f3(v["pfb_err"]), f3(v["gp_err_k005"]),
                 f2(v["pfb_cover"]), f2(v["gp_cover_k0"]), f2(v["gp_cover_k005"]), f2(v["pfb_width"]), f2(v["gp_width_k005"])])
S.append(wide_table("Experiment C, Bedrosian violations (20 realisations per bandwidth): median relative amplitude error of the Hilbert transform, SST, PFB and the GP with $\\kappa=0.05$; mean coverage of the 95\\% bands of the PFB and of the GP with $\\kappa=0$ and $0.05$; median band width relative to the envelope root mean square.",
                    "tab:g_c", ["$B/f_0$", "Hilbert", "SST", "PFB", "GP $\\kappa{=}0.05$", "cov.\\ PFB", "cov.\\ GP $\\kappa{=}0$",
                                "cov.\\ GP $\\kappa{=}0.05$", "width PFB", "width GP $\\kappa{=}0.05$"], rows))
rows = []
for ltr in ("1", "4"):
    d = ge[f"LTR_{ltr}"]
    for m, lab in (("two", "two-channel GP"), ("reg", "regression on $O$"), ("single", "one-channel GP"),
                   ("sst", "SST"), ("pfb", "PFB")):
        rows.append([f"$1{{:}}{ltr}$", lab, f3(d[m]["amp_err_median"]), f3(d[m]["if_err_median"]),
                     (f2(d["pfb"]["amp_cov_mean"]) + f" ({f2(d['pfb']['amp_cov_se'])})") if m == "pfb" else ""])
S.append(table("Experiment E2, oscillation under real alpha leakage: median relative amplitude error, median absolute frequency error (Hz) and, for the PFB, mean amplitude coverage (standard error over subjects). The two-channel GP has the lower error in at least 90\\% of the segments against SST and PFB at both ratios.",
               "tab:g_e2", ["ratio", "method", "amp.", "freq.", "cov."], rows, "llccc"))

# ------------------------------------------------------------------ S2
he, hr = J("exp_h_e2_summary.json"), J("exp_h_erd.json")
S.append(r"""\section{Sensitivity to the prior of the mu component}
The spectral-mixture prior of the mu component is defined by bounds on its centre and on its standard deviation. In Experiment E2 the baseline is a centre between 7 and 13.5\,Hz and a standard deviation between 0.05 and 1.5\,Hz; the variants are a wider range of centres (6 to 15\,Hz), a broader maximum width (up to 3\,Hz) and a higher minimum width (0.5\,Hz). In the ERD analysis the baseline has a minimum width of 0.5\,Hz; the variants are a wider range of centres, a narrower minimum width (0.25\,Hz) and a broader maximum width (3\,Hz). All other settings are unchanged and the hyperparameters are refitted under each prior.
""")
rows = []
for ltr in ("1", "4"):
    for nm, lab in (("baseline", "baseline"), ("wide_centre", "centre 6 to 15 Hz"), ("broad_sd", "sd up to 3 Hz"),
                    ("floor_sd", "sd at least 0.5 Hz")):
        v = he[f"LTR_{ltr}"][nm]
        rows.append([f"$1{{:}}{ltr}$", lab, f3(v["amp_err_median"]), f3(v["if_err_median"]), f2(v["amp_cov_mean"])])
S.append(table("Experiment E2 under alternative mu priors: two-channel GP median relative amplitude error, median frequency error (Hz) and mean amplitude coverage.",
               "tab:h_e2", ["ratio", "prior", "amp.", "freq.", "cov."], rows, "llccc"))
ps = hr["per_subject"]
rows = []
for s, r in ps.items():
    rows.append([s] + [f"{r[k]['est']:+.2f} {ci(r[k]['ci'])}" for k in ("baseline", "wide_centre", "narrow_sd", "broad_sd")])
sm = hr["summary"]
rows.append(["below 0"] + [str(sm[k]["n_ci_below_0"]) for k in ("baseline", "wide_centre", "narrow_sd", "broad_sd")])
S.append(wide_table("ERD of the right-fist condition under alternative mu priors, two channels (C3 and $O$): posterior median and 95\\% credible interval per subject, and number of subjects whose interval lies below zero.",
                    "tab:h_erd", ["subject", "baseline", "centre 6 to 15 Hz", "sd at least 0.25 Hz", "sd up to 3 Hz"], rows, "lcccc"))
S.append(r"""The detections are unchanged under all variants. A wider range of centres or a narrower minimum width changes the estimate in two subjects only (S003 and S010, whose fitted mu centre moves); a broader maximum width lets the mu component absorb part of the broadband background and lowers the magnitude of the ERD in most subjects (median $-20\%$ against $-36\%$), with narrower intervals.
""")

# ------------------------------------------------------------------ S3
rows = []
for s, r in ps.items():
    rows.append([s, f"{r['baseline']['est']:+.2f} {ci(r['baseline']['ci'])}"] +
                [f"{q['est']:+.2f} {ci(q['ci'])}" for q in r["per_run_fit"]] +
                [f"{r['propagated']['est']:+.2f} {ci(r['propagated']['ci'])}"])
S.append(r"""\section{Propagation of hyperparameter uncertainty in the ERD}
The ERD posterior of the main text conditions on hyperparameters fitted on the rest blocks of the three runs pooled. As a resampling estimate of the uncertainty this ignores, we refit the hyperparameters on the rest blocks of each run separately, compute the ERD posterior under each of the three fits (all blocks of all runs enter the likelihood of the mu power), and mix the three posteriors with equal weights. Table~\ref{tab:h_prop} reports the result. The intervals widen by a median factor of """ + f"{sm['width_ratio_propagated_vs_baseline_median']:.1f}" + r""" and the ERD remains below zero in six subjects. In S010 the three fits place the mu component at different frequencies and the propagated interval is uninformative; in S001 one run gives a much stronger desynchronization than the other two. The fit on one run uses about 15 rest blocks, against 45 for the pooled fit, so this check overstates the variability of the pooled estimate; it is an upper bound rather than a calibrated posterior. A full treatment would sample the hyperparameters, which with 23 parameters and multimodal quasi-likelihoods we leave for future work.
""")
S.append(wide_table("ERD with hyperparameters fitted on each run separately, and the equal-weight mixture: posterior median and 95\\% interval.",
                    "tab:h_prop", ["subject", "pooled fit", "fit on R03", "fit on R07", "fit on R11", "mixture"], rows, "lccccc"))

# ------------------------------------------------------------------ S4
rb = J("exp_e2_robust_summary.json")
rb.update(J("exp_e2_robust_summary_colored.json"))
rows = []
for k, lab in (("leak_into_O_0.1", "target in $O$, $\\delta=0.1$"), ("leak_into_O_0.3", "target in $O$, $\\delta=0.3$"),
               ("coupled_0.3", "target coupled to alpha, $0.3$"), ("colored_noise_0.2", "pink sensor noise, $0.2$")):
    v = rb[k]
    rows.append([lab, f3(v["two"]["amp_err_median"]), f3(v["two"]["if_err_median"]),
                 f"{f2(v['two']['amp_cov_mean'])} ({f2(v['two']['amp_cov_se_subjects'])})",
                 f3(v["reg"]["amp_err_median"]), f3(v["reg"]["if_err_median"]), f3(v["single"]["amp_err_median"]),
                 pct(v["frac_two_better_amp_vs_reg"])])
S.append(r"""\section{Robustness to the reference-channel assumptions}
Experiment E2 assumes that the mu component is absent from $O$ and independent of the other components. We break each assumption at leakage ratio $1{:}4$: the reference becomes $O+\delta T$, or the target becomes $\sqrt{1-c^2}\,T+c\,A_O$ with $A_O$ the alpha-band part of $O$ rescaled to the power of $T$, the ground truth being the analytic signal of the new target. Finally, independent $1/f$ sensor noise with $20\%$ of the variance of each channel is added to $C_3^*$ and to $O$, while the model keeps white sensor noise. The hyperparameters are refitted in each condition.
""")
S.append(wide_table("Experiment E2 at $1{:}4$ with the reference assumptions broken: median amplitude and frequency (Hz) errors and mean amplitude coverage (standard error over subjects) of the two-channel GP, errors of regression on $O$ and of the one-channel GP, and share of segments where the two-channel GP beats regression on amplitude.",
                    "tab:robust", ["condition", "amp.\\ GP", "freq.\\ GP", "cov.\\ GP", "amp.\\ reg.", "freq.\\ reg.", "amp.\\ 1-ch.", "GP$<$reg."], rows, "lccccccc"))

# ------------------------------------------------------------------ S5
bs = J("exp_e3_bootstrap.json")
rows = []
for s, r in bs["per_subject"].items():
    a, b = r["two"], r["c3"]
    rows.append([s, ci(a["post_ci"]), ci(a["iid_ci"]), ci(a["mb_ci"]), f"{a['lag1']:+.2f} ({a['lag1_p']:.3f})",
                 ci(b["post_ci"]), ci(b["mb_ci"])])
S.append(r"""\section{Block dependence and bootstrap intervals for the ERD}
The ERD posterior treats the 4\,s blocks of one condition as independent with a common mu power. We compute, for each block, the maximum-likelihood log power of the mu component, subtract its condition mean within each run, and estimate the lag-1 correlation of these residuals along the onset order of each run, with a permutation test (2000 permutations within runs). We then compare the posterior interval of the ERD with two bootstrap intervals of the posterior median: resampling blocks with replacement within condition and run (iid), and resampling runs of three consecutive blocks within each run, which keeps short-range dependence (moving block). Each bootstrap uses 2000 replicates.
""")
S.append(wide_table("ERD intervals: posterior, iid bootstrap and moving-block bootstrap with C3 and $O$; lag-1 correlation of the per-block power residuals ($p$ value); posterior and moving-block intervals with C3 only.",
                    "tab:boot", ["subject", "posterior", "iid", "moving block", "lag 1 ($p$)", "posterior C3", "moving block C3"], rows, "lcccccc"))
st, sc = bs["summary"]["two"], bs["summary"]["c3"]
S.append(f"""The median interval widths are {100 * st['post_width_med']:.0f}, {100 * st['iid_width_med']:.0f} and {100 * st['mb_width_med']:.0f} percentage points for the posterior, iid and moving-block intervals with C3 and $O$, and {100 * sc['post_width_med']:.0f} and {100 * sc['mb_width_med']:.0f} with C3 alone. Since the iid bootstrap already widens the intervals almost as much as the moving-block bootstrap, most of the excess comes from variation of the mu power between blocks of one condition rather than from dependence between adjacent blocks. The ERD moving-block interval excludes zero in {st['n_mb_below0']} subjects with C3 and $O$ and in {sc['n_mb_below0']} with C3 alone.
""")

# ------------------------------------------------------------------ S6
mc = J("mc_standard_errors.json")
rows = [["B, GP, all cells", f"{mc['B_gp_coverage'][0]:.3f}", f"{mc['B_gp_coverage'][1]:.3f}", str(mc["B_gp_coverage"][2])]]
for k in ("0.0", "0.05"):
    for br, v in mc[f"C_kappa{k}"].items():
        rows.append([f"C, $\\kappa={k}$, $B/f_0={br}$", f"{v[0]:.3f}", f"{v[1]:.3f}", str(v[2])])
for m, lab in (("two", "two-channel GP"), ("twoC3only", "same prior, C3 only"), ("single", "one-channel GP")):
    for l in ("1.0", "4.0"):
        v = mc[f"E2_{m}_ltr{l}"]
        rows.append([f"E2, {lab}, $1{{:}}{l[0]}$", f"{v[0]:.3f}", f"{v[1]:.3f}", str(v[2])])
S.append(r"""\section{Monte Carlo standard errors of the coverage figures}
Table~\ref{tab:mc} gives the mean coverage of the 95\% bands reported in the main text with its Monte Carlo standard error. In Experiment B the unit is a cell of the grid (one realisation each), in C a realisation, and in E2 a subject (mean over its eight segments). Coverage within one realisation is a mean over dependent time samples; the standard errors are therefore computed over the independent units, not over samples. Median band widths are reported with each experiment in the main text and in Tables S1 to S3.
""")
S.append(table("Mean coverage, Monte Carlo standard error and number of independent units.", "tab:mc",
               ["experiment", "coverage", "s.e.", "$n$"], rows, "lccc"))

S.append(r"""\begin{thebibliography}{1}
\bibitem{TurnerSahani2014} R.~E. Turner and M.~Sahani, ``Time-frequency analysis as probabilistic inference,'' \emph{IEEE Transactions on Signal Processing}, vol.~62, no.~23, pp. 6171--6183, 2014.
\end{thebibliography}
\end{document}
""")
OUT.write_text("\n".join(S))
print("written", OUT)
