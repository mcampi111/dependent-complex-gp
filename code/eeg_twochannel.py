"""Two-channel dependent complex GP for EEG: C3 observed together with an occipital channel.

Model (all components spectral mixtures, hyperparameters in Hz):
    C3(t) = M(t) + L(t) + B_C(t) + beta(t) + e_C(t)
    O(t)  =        A(t) + B_O(t)          + e_O(t)
with
    M      local mu rhythm, observed in C3 only (the target);
    A      occipital alpha; its image in C3 is L = g_r A + g_i HA, a complex gain
           g = g_r + i g_i, so the C3/O cross-spectrum of this component is
           (g_r + i g_i sgn f) S_A(f) and can carry any phase;
    B_C,B_O background, a narrow plus a broad component centred at 0 Hz (an
           approximation of 1/f), each with channel variances and a complex
           coherence rho e^{i psi} between C3 and O (common reference, volume
           conduction);
    beta   C3 only; e_C, e_O white noise.

In the time domain the cross-covariance of a component with gain (c_r, c_i) is
c_r k(tau) + c_i h(tau), with h the Hilbert transform of k (Appendix B): the
quadrature machinery of the paper is what makes an arbitrary cross-phase
representable by a real-valued bivariate GP.

Hyperparameters: multivariate Whittle likelihood on the Welch cross-spectral matrix
of a training stretch,  sum_f  log det S(f) + tr(S(f)^{-1} P(f)).
"""
from pathlib import Path

import numpy as np
import mne
from scipy.linalg import toeplitz, cho_factor, cho_solve
from scipy.optimize import minimize
from scipy.signal import butter, sosfiltfilt, decimate, csd

from eeg_common import FS, SEG, sm_lag, hilbert_sm

DATA2 = Path(__file__).resolve().parent.parent / "data" / "eegmmidb"

# (centre lo, centre hi, sd lo, sd hi) in Hz
B_BG = (0.3, 4.0)     # narrow background (slow activity)
B_BG2 = (3.0, 25.0)   # broad background; together they approximate 1/f
B_ALPHA = (7.0, 13.5, 0.05, 1.5)
B_MU = (7.0, 13.5, 0.05, 1.5)
B_BETA = (14.0, 30.0, 0.2, 6.0)
GMAX = 5.0

NAMES = ["bg_lsd", "bg_lvC", "bg_lvO", "bg_rho", "bg_psi",
         "bg2_lsd", "bg2_lvC", "bg2_lvO", "bg2_rho", "bg2_psi",
         "a_mu", "a_lsd", "a_lv", "a_gr", "a_gi",
         "m_mu", "m_lsd", "m_lv",
         "b_mu", "b_lsd", "b_lv",
         "lnC", "lnO"]


def _prep(x):
    sos = butter(4, [1.0, 35.0], btype="band", fs=160.0, output="sos")
    return decimate(sosfiltfilt(sos, x), 2, zero_phase=True)


def load_pair(subject, run, c3="raw", data=None):
    """C3 (raw monopolar or small Laplacian) and the occipital mean (O1, Oz, O2), 80 Hz, uV."""
    data = Path(data) if data else DATA2
    raw = mne.io.read_raw_edf(data / f"{subject}{run}.edf", preload=True, verbose=False)
    d = raw.get_data() * 1e6
    ch = raw.ch_names
    g = lambda n: d[ch.index(n)]
    if c3 == "raw":
        xc = g("C3..")
    else:
        xc = g("C3..") - 0.25 * (g("C5..") + g("C1..") + g("Fc3.") + g("Cp3."))
    xo = (g("O1..") + g("Oz..") + g("O2..")) / 3.0
    return _prep(xc), _prep(xo), raw.annotations


def welch_matrix(xc, xo, nperseg=SEG):
    f, Pcc = csd(xc, xc, fs=FS, nperseg=nperseg)
    _, Poo = csd(xo, xo, fs=FS, nperseg=nperseg)
    _, Pco = csd(xc, xo, fs=FS, nperseg=nperseg)
    P = np.empty((len(f), 2, 2), complex)
    P[:, 0, 0], P[:, 1, 1] = Pcc.real, Poo.real
    P[:, 0, 1], P[:, 1, 0] = Pco, np.conj(Pco)
    return f, P


def _gauss_psd(f, mu, sd, var):
    """One-sided PSD (Welch convention) of a spectral-mixture component."""
    g = lambda c: np.exp(-0.5 * ((f - c) / sd) ** 2) / (np.sqrt(2 * np.pi) * sd)
    return var * (g(mu) + g(-mu))


class TwoChannelModel:
    def __init__(self, mu_bounds=B_MU):
        self.tau = np.arange(SEG)
        self.mu_bounds = mu_bounds

    # ---------------------------------------------------------------- parameters
    def unpack(self, p):
        q = dict(zip(NAMES, p))
        out = {
            "bg": dict(sd=np.exp(q["bg_lsd"]), vC=np.exp(q["bg_lvC"]), vO=np.exp(q["bg_lvO"]),
                       rho=0.99 / (1 + np.exp(-q["bg_rho"])), psi=q["bg_psi"],
                       sd2=np.exp(q["bg2_lsd"]), vC2=np.exp(q["bg2_lvC"]), vO2=np.exp(q["bg2_lvO"]),
                       rho2=0.99 / (1 + np.exp(-q["bg2_rho"])), psi2=q["bg2_psi"]),
            "alpha": dict(mu=q["a_mu"], sd=np.exp(q["a_lsd"]), v=np.exp(q["a_lv"]),
                          gr=q["a_gr"], gi=q["a_gi"]),
            "mu": dict(mu=q["m_mu"], sd=np.exp(q["m_lsd"]), v=np.exp(q["m_lv"])),
            "beta": dict(mu=q["b_mu"], sd=np.exp(q["b_lsd"]), v=np.exp(q["b_lv"])),
            "nC": np.exp(q["lnC"]), "nO": np.exp(q["lnO"]),
        }
        return out

    def spectral_matrix(self, f, th):
        """Model S(f) (one-sided, Welch convention, same cross convention as scipy csd)."""
        bg, a, m, b = th["bg"], th["alpha"], th["mu"], th["beta"]
        sb = _gauss_psd(f, 0.0, bg["sd"], 1.0)
        sb2 = _gauss_psd(f, 0.0, bg["sd2"], 1.0)
        sa = _gauss_psd(f, a["mu"], a["sd"], a["v"])
        S = np.zeros((len(f), 2, 2), complex)
        S[:, 0, 0] = (_gauss_psd(f, m["mu"], m["sd"], m["v"]) + (a["gr"] ** 2 + a["gi"] ** 2) * sa
                      + bg["vC"] * sb + bg["vC2"] * sb2
                      + _gauss_psd(f, b["mu"], b["sd"], b["v"]) + 2 * th["nC"] / FS)
        S[:, 1, 1] = sa + bg["vO"] * sb + bg["vO2"] * sb2 + 2 * th["nO"] / FS
        e1 = bg["rho"] * np.exp(1j * bg["psi"])
        e2 = bg["rho2"] * np.exp(1j * bg["psi2"])
        S[:, 0, 1] = ((a["gr"] + 1j * a["gi"]) * sa + e1 * np.sqrt(bg["vC"] * bg["vO"]) * sb
                      + e2 * np.sqrt(bg["vC2"] * bg["vO2"]) * sb2)
        S[:, 1, 0] = np.conj(S[:, 0, 1])
        return S

    # ---------------------------------------------------------------- fitting
    def fit_whittle(self, xc, xo, n_random=6, rng=None, fmin=0.5, fmax=36.0):
        rng = rng or np.random.default_rng(0)
        f, P = welch_matrix(xc, xo)
        sel = (f > fmin) & (f < fmax)
        f, P = f[sel], P[sel]
        vc, vo = xc.var(), xo.var()

        def obj(p):
            S = self.spectral_matrix(f, self.unpack(p))
            det = (S[:, 0, 0] * S[:, 1, 1] - np.abs(S[:, 0, 1]) ** 2).real
            if np.any(det <= 0):
                return 1e12
            inv = np.empty_like(S)
            inv[:, 0, 0], inv[:, 1, 1] = S[:, 1, 1], S[:, 0, 0]
            inv[:, 0, 1], inv[:, 1, 0] = -S[:, 0, 1], -S[:, 1, 0]
            inv /= det[:, None, None]
            tr = np.einsum("fij,fji->f", inv, P).real
            return np.sum(np.log(det) + tr)

        lv = lambda v: (np.log(v * 1e-4), np.log(v * 10))
        bounds = [(np.log(B_BG[0]), np.log(B_BG[1])), lv(vc), lv(vo), (-6, 6), (-np.pi, np.pi),
                  (np.log(B_BG2[0]), np.log(B_BG2[1])), lv(vc), lv(vo), (-6, 6), (-np.pi, np.pi),
                  B_ALPHA[:2], (np.log(B_ALPHA[2]), np.log(B_ALPHA[3])), lv(vo), (-GMAX, GMAX), (-GMAX, GMAX),
                  self.mu_bounds[:2], (np.log(self.mu_bounds[2]), np.log(self.mu_bounds[3])), lv(vc),
                  B_BETA[:2], (np.log(B_BETA[2]), np.log(B_BETA[3])), lv(vc),
                  (np.log(vc * 1e-5), np.log(vc)), (np.log(vo * 1e-5), np.log(vo))]
        # data-driven start: alpha at the occipital peak, mu at the C3 peak of the
        # part of the C3 spectrum not explained by O
        band = (f >= 7) & (f <= 13.5)
        Poo, Pcc = P[:, 1, 1].real, P[:, 0, 0].real
        resid = Pcc - np.abs(P[:, 0, 1]) ** 2 / Poo
        fa = f[band][np.argmax(Poo[band] * f[band])]
        fm = f[band][np.argmax(resid[band] * f[band])]
        i = np.argmin(np.abs(f - fa))
        g0 = P[i, 0, 1] / Poo[i]
        best = None
        for r_ in range(n_random + 1):
            if r_ == 0:
                p0 = [np.log(2.0), np.log(vc / 2), np.log(vo / 2), 0.0, 0.0,
                      np.log(8.0), np.log(vc / 4), np.log(vo / 4), 0.0, 0.0,
                      fa, np.log(0.6), np.log(vo / 3), g0.real, g0.imag,
                      fm, np.log(max(0.6, self.mu_bounds[2])), np.log(vc / 10),
                      20.0, np.log(2.0), np.log(vc / 20),
                      np.log(vc * 0.01), np.log(vo * 0.01)]
            else:
                p0 = [np.log(rng.uniform(*B_BG)), np.log(vc / 2), np.log(vo / 2), rng.normal(), rng.uniform(-np.pi, np.pi),
                      np.log(rng.uniform(*B_BG2)), np.log(vc / 4), np.log(vo / 4), rng.normal(), rng.uniform(-np.pi, np.pi),
                      rng.uniform(*B_ALPHA[:2]), np.log(rng.uniform(*B_ALPHA[2:])), np.log(vo / 3),
                      rng.normal(0, 0.5), rng.normal(0, 0.5),
                      rng.uniform(*self.mu_bounds[:2]), np.log(rng.uniform(*self.mu_bounds[2:])), np.log(vc / 10),
                      rng.uniform(*B_BETA[:2]), np.log(rng.uniform(*B_BETA[2:])), np.log(vc / 20),
                      np.log(vc * 0.01), np.log(vo * 0.01)]
            p0 = np.clip(p0, [b[0] for b in bounds], [b[1] for b in bounds])
            r = minimize(obj, p0, method="L-BFGS-B", bounds=bounds, options={"maxiter": 1500})
            if best is None or r.fun < best.fun:
                best = r
        self.p = best.x
        self.th = self.unpack(best.x)
        self.whittle = best.fun
        self.fit_f, self.fit_P = f, P
        self.fit_S = self.spectral_matrix(f, self.th)
        return self

    # ---------------------------------------------------------------- time domain
    def _blocks(self):
        th, t = self.th, self.tau
        bg, a, m, b = th["bg"], th["alpha"], th["mu"], th["beta"]
        T = lambda k, kn=None: toeplitz(k, k if kn is None else kn)
        kb1, kb2 = sm_lag(0.0, bg["sd"], 1.0, t), sm_lag(0.0, bg["sd2"], 1.0, t)
        hb1, hb2 = hilbert_sm(0.0, bg["sd"], 1.0, t), hilbert_sm(0.0, bg["sd2"], 1.0, t)
        hb1n, hb2n = hilbert_sm(0.0, bg["sd"], 1.0, -t), hilbert_sm(0.0, bg["sd2"], 1.0, -t)
        ka = sm_lag(a["mu"], a["sd"], a["v"], t)
        ha = hilbert_sm(a["mu"], a["sd"], a["v"], t)
        han = hilbert_sm(a["mu"], a["sd"], a["v"], -t)
        Km = T(sm_lag(m["mu"], m["sd"], m["v"], t))
        Hm = T(hilbert_sm(m["mu"], m["sd"], m["v"], t), hilbert_sm(m["mu"], m["sd"], m["v"], -t))
        Kb1, Kb2 = T(kb1), T(kb2)
        Ka = T(ka)
        Kbeta = T(sm_lag(b["mu"], b["sd"], b["v"], t))
        g2 = a["gr"] ** 2 + a["gi"] ** 2
        Kcc = Km + g2 * Ka + bg["vC"] * Kb1 + bg["vC2"] * Kb2 + Kbeta
        Koo = Ka + bg["vO"] * Kb1 + bg["vO2"] * Kb2
        c1 = bg["rho"] * np.sqrt(bg["vC"] * bg["vO"])
        c2 = bg["rho2"] * np.sqrt(bg["vC2"] * bg["vO2"])
        # Cov(C(t_i), O(t_j)) = sum_c c_r k(t_i - t_j) + c_i h(t_i - t_j)
        Kco = (a["gr"] * Ka + a["gi"] * T(ha, han)
               + c1 * (np.cos(bg["psi"]) * Kb1 + np.sin(bg["psi"]) * T(hb1, hb1n))
               + c2 * (np.cos(bg["psi2"]) * Kb2 + np.sin(bg["psi2"]) * T(hb2, hb2n)))
        return dict(Km=Km, Hm=Hm, Kcc=Kcc, Koo=Koo, Kco=Kco)

    def posterior(self, xc, xo, obs_c, use_o=True):
        """Condition on C3 at obs_c and (if use_o) on O at every sample."""
        B = self._blocks()
        self.B, self.obs_c, self.use_o = B, np.asarray(obs_c), use_o
        oc = self.obs_c
        if use_o:
            K = np.block([[B["Kcc"][np.ix_(oc, oc)], B["Kco"][oc]],
                          [B["Kco"][oc].T, B["Koo"]]])
            K[np.diag_indices(len(oc))] += self.th["nC"]
            K[len(oc):, len(oc):][np.diag_indices(SEG)] += self.th["nO"]
            y = np.concatenate([xc[oc], xo])
        else:
            K = B["Kcc"][np.ix_(oc, oc)] + self.th["nC"] * np.eye(len(oc))
            y = xc[oc]
        self.cf = cho_factor(K, lower=True)
        self.alpha_vec = cho_solve(self.cf, y)
        return self

    def _cross_obs(self, Kc, Ko):
        """Stack the cross-covariance of a latent with (C3 obs, O)."""
        oc = self.obs_c
        return np.hstack([Kc[:, oc], Ko]) if self.use_o else Kc[:, oc]

    def mu_xy(self):
        """Posterior mean and covariance of (X_M, Y_M) = (M, HM) on the segment."""
        B = self.B
        Z = np.zeros((SEG, SEG))
        G = np.vstack([self._cross_obs(B["Km"], Z), self._cross_obs(B["Hm"], Z)])
        mean = G @ self.alpha_vec
        prior = np.block([[B["Km"], B["Hm"].T], [B["Hm"], B["Km"]]])
        cov = prior - G @ cho_solve(self.cf, G.T)
        return mean, 0.5 * (cov + cov.T)

    def predict_c(self, idx):
        B = self.B
        G = self._cross_obs(B["Kcc"][idx], B["Kco"][idx])
        mean = G @ self.alpha_vec
        var = np.diag(B["Kcc"][np.ix_(idx, idx)]) - np.einsum("ij,ji->i", G, cho_solve(self.cf, G.T)) + self.th["nC"]
        return mean, var

    def mu_logscale(self, xc, xo, use_o=True, grid=np.linspace(-6, 6, 241)):
        """Epoch-level power of the mu component.

        All hyperparameters are kept at their fitted values except the mu variance,
        v_M exp(s). The exact Gaussian log likelihood of the epoch as a function of s
        is evaluated through the generalized eigenvalues of (K_M, K_rest), and the
        log likelihood is returned on a grid of s; summed over the epochs of one
        condition and normalized (flat prior on the grid), it gives the posterior of
        the condition-specific log scale of the mu variance.
        """
        B = self._blocks()
        Z = np.zeros((SEG, SEG))
        if use_o:
            Krest = np.block([[B["Kcc"] - B["Km"], B["Kco"]], [B["Kco"].T, B["Koo"]]])
            Krest[np.diag_indices(SEG)] += self.th["nC"]
            Krest[SEG:, SEG:][np.diag_indices(SEG)] += self.th["nO"]
            KM = np.block([[B["Km"], Z], [Z, Z]])
            y = np.concatenate([xc, xo])
        else:
            Krest = B["Kcc"] - B["Km"] + self.th["nC"] * np.eye(SEG)
            KM = B["Km"]
            y = xc
        L = np.linalg.cholesky(Krest)
        Li = np.linalg.solve(L, np.eye(len(y)))
        lam, U = np.linalg.eigh(Li @ KM @ Li.T)
        lam = np.clip(lam, 0, None)
        z2 = (U.T @ (Li @ y)) ** 2
        ll = np.array([-0.5 * np.sum(np.log1p(np.exp(s) * lam) + z2 / (1 + np.exp(s) * lam)) for s in grid])
        return grid, ll

    # ---------------------------------------------------------------- theory
    def ambiguity(self, use_o=True):
        """Fraction of mu power left undetermined (Prop. 4 and its multichannel form)."""
        f = np.linspace(0.05, FS / 2, 4000)
        S = self.spectral_matrix(f, self.th).copy()
        S[:, 0, 0] += 0  # noise already included
        m = self.th["mu"]
        sm = _gauss_psd(f, m["mu"], m["sd"], m["v"])
        if use_o:
            det = (S[:, 0, 0] * S[:, 1, 1] - np.abs(S[:, 0, 1]) ** 2).real
            inv_cc = S[:, 1, 1].real / det
        else:
            inv_cc = 1.0 / S[:, 0, 0].real
        D = sm - sm ** 2 * inv_cc
        return float(D.sum() / sm.sum())

    def summary(self):
        th = self.th
        a, bg = th["alpha"], th["bg"]
        f = np.linspace(7, 13.5, 400)
        S = self.spectral_matrix(f, th)
        coh_peak = np.abs(S[:, 0, 1]) ** 2 / (S[:, 0, 0].real * S[:, 1, 1].real)
        sa = _gauss_psd(f, a["mu"], a["sd"], a["v"])
        leak = (a["gr"] ** 2 + a["gi"] ** 2) * sa
        sm = _gauss_psd(f, th["mu"]["mu"], th["mu"]["sd"], th["mu"]["v"])
        return dict(alpha_hz=float(a["mu"]), alpha_sd=float(a["sd"]),
                    mu_hz=float(th["mu"]["mu"]), mu_sd=float(th["mu"]["sd"]),
                    gain_abs=float(np.hypot(a["gr"], a["gi"])),
                    gain_phase_deg=float(np.degrees(np.arctan2(a["gi"], a["gr"]))),
                    bg_rho=float(bg["rho"]), bg_psi_deg=float(np.degrees(bg["psi"])), bg2_rho=float(bg["rho2"]),
                    max_coh_7_13=float(coh_peak.max()),
                    leak_share_7_13=float(leak.sum() / S[:, 0, 0].real.sum()),
                    mu_share_7_13=float(sm.sum() / S[:, 0, 0].real.sum()),
                    amb_single=self.ambiguity(False), amb_two=self.ambiguity(True))
