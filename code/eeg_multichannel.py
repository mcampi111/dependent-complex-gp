"""P-channel generalization of eeg_twochannel: channel 0 is C3, channel 1 is the
occipital mean O, further channels are additional references (here the frontal
mean F of Fp1, Fpz, Fp2).

Every component c has a spectral-mixture shape s_c(f) and a Hermitian positive
semidefinite coefficient matrix B_c (cross-spectral convention of scipy.csd):
    S(f) = sum_c s_c(f) B_c + diag(2 n_p / FS).
In the time domain block (p, q) of the covariance is
    sum_c Re(B_c,pq) K_c + Im(B_c,pq) H_c,
with K_c the kernel and H_c its Hilbert transform (Appendix B of the paper).
Components:
  mu, beta   rank one, b = (1, 0, g_3, ..., g_P): present at C3 and possibly at the
             extra references with complex gains, absent from O;
  alpha      rank one, b = (g_C, 1, g_3, ..., g_P): defined as the component seen at O;
  bg1, bg2   narrow and broad components centred at 0 Hz with full B = L L^H.
"""
import numpy as np
import mne
from scipy.linalg import toeplitz, cho_factor, cho_solve
from scipy.optimize import minimize
from scipy.signal import csd

from eeg_common import FS, SEG, sm_lag, hilbert_sm
from eeg_twochannel import _prep, _gauss_psd, DATA2, B_ALPHA, B_MU, B_BETA, B_BG, B_BG2, GMAX

GROUPS = {"F": ("Fp1.", "Fpz.", "Fp2."), "O": ("O1..", "Oz..", "O2..")}


def load_channels(subject, run, refs=("O", "F"), data=None):
    data = data or DATA2
    raw = mne.io.read_raw_edf(data / f"{subject}{run}.edf", preload=True, verbose=False)
    d = raw.get_data() * 1e6
    ch = raw.ch_names
    out = [_prep(d[ch.index("C3..")])]
    for r in refs:
        out.append(_prep(np.mean([d[ch.index(n)] for n in GROUPS[r]], axis=0)))
    return np.array(out), raw.annotations


def welch_P(X, nperseg=SEG):
    P = X.shape[0]
    f, _ = csd(X[0], X[0], fs=FS, nperseg=nperseg)
    M = np.empty((len(f), P, P), complex)
    for p in range(P):
        for q in range(P):
            M[:, p, q] = csd(X[p], X[q], fs=FS, nperseg=nperseg)[1]
    return f, M


class MultiChannelModel:
    def __init__(self, P, mu_bounds=B_MU):
        self.P = P
        self.mu_bounds = mu_bounds
        self.tau = np.arange(SEG)
        nL = P + P * (P - 1)                  # log-diagonal + complex off-diagonal
        self.layout = [("mu", 3 + 2 * (P - 2)), ("beta", 3 + 2 * (P - 2)),
                       ("alpha", 3 + 2 * (P - 1)), ("bg1", 1 + nL), ("bg2", 1 + nL), ("noise", P)]

    # ------------------------------------------------------------------ params
    def _split(self, p):
        out, i = {}, 0
        for name, n in self.layout:
            out[name] = p[i:i + n]
            i += n
        return out

    def _L(self, q):
        P = self.P
        L = np.zeros((P, P), complex)
        L[np.diag_indices(P)] = np.exp(q[:P])
        k = P
        for i in range(P):
            for j in range(i):
                L[i, j] = q[k] + 1j * q[k + 1]
                k += 2
        return L

    def unpack(self, p):
        P, s = self.P, self._split(p)
        th = {}
        for name in ("mu", "beta"):
            q = s[name]
            b = np.zeros(P, complex)
            b[0] = 1.0
            for j in range(2, P):
                b[j] = q[3 + 2 * (j - 2)] + 1j * q[4 + 2 * (j - 2)]
            th[name] = dict(mu=q[0], sd=np.exp(q[1]), v=np.exp(q[2]), B=np.exp(q[2]) * np.outer(b, b.conj()), b=b)
        q = s["alpha"]
        b = np.ones(P, complex)
        b[0] = q[3] + 1j * q[4]
        for j in range(2, P):
            b[j] = q[5 + 2 * (j - 2)] + 1j * q[6 + 2 * (j - 2)]
        th["alpha"] = dict(mu=q[0], sd=np.exp(q[1]), v=np.exp(q[2]), B=np.exp(q[2]) * np.outer(b, b.conj()), b=b)
        for name in ("bg1", "bg2"):
            q = s[name]
            L = self._L(q[1:])
            th[name] = dict(mu=0.0, sd=np.exp(q[0]), v=1.0, B=L @ L.conj().T)
        th["noise"] = np.exp(s["noise"])
        return th

    def comps(self, th):
        return [th[c] for c in ("mu", "beta", "alpha", "bg1", "bg2")]

    def spectral_matrix(self, f, th):
        S = np.zeros((len(f), self.P, self.P), complex)
        for c in self.comps(th):
            S += _gauss_psd(f, c["mu"], c["sd"], 1.0)[:, None, None] * c["B"][None]
        S[:, np.arange(self.P), np.arange(self.P)] += 2 * th["noise"] / FS
        return S

    # ------------------------------------------------------------------ fit
    def fit_whittle(self, X, n_random=4, rng=None, fmin=0.5, fmax=36.0):
        P = self.P
        rng = rng or np.random.default_rng(0)
        f, M = welch_P(X)
        sel = (f > fmin) & (f < fmax)
        f, M = f[sel], M[sel]
        var = X.var(axis=1)

        def obj(p):
            S = self.spectral_matrix(f, self.unpack(p))
            sign, ld = np.linalg.slogdet(S)
            if np.any(sign.real <= 0):
                return 1e12
            tr = np.einsum("fii->f", np.linalg.solve(S, M)).real
            return float(np.sum(ld.real + tr))

        band = (f >= 7) & (f <= 13.5)
        Poo, Pcc = M[:, 1, 1].real, M[:, 0, 0].real
        resid = Pcc - np.abs(M[:, 0, 1]) ** 2 / Poo
        fa = f[band][np.argmax(Poo[band] * f[band])]
        fm = f[band][np.argmax(resid[band] * f[band])]
        ia, im = np.argmin(np.abs(f - fa)), np.argmin(np.abs(f - fm))
        C = np.cov(X)
        Lc = np.linalg.cholesky(0.4 * C)

        def Lparams(L):
            q = list(np.log(np.diag(L).real))
            for i in range(P):
                for j in range(i):
                    q += [L[i, j].real, 0.0]
            return q

        def gains_rel(i, ref):
            return [(M[i, j, ref] / M[i, ref, ref]) for j in range(P)]

        lv = lambda v: (np.log(v * 1e-4), np.log(v * 10))
        bounds, p0 = [], []
        # mu
        bounds += [self.mu_bounds[:2], (np.log(self.mu_bounds[2]), np.log(self.mu_bounds[3])), lv(var[0])]
        bounds += [(-GMAX, GMAX)] * (2 * (P - 2))
        gm = gains_rel(im, 0)
        p0 += [fm, np.log(max(0.6, self.mu_bounds[2])), np.log(var[0] / 10)]
        for j in range(2, P):
            p0 += [np.conj(gm[j]).real * 0.5, np.conj(gm[j]).imag * 0.5]
        # beta
        bounds += [B_BETA[:2], (np.log(B_BETA[2]), np.log(B_BETA[3])), lv(var[0])] + [(-GMAX, GMAX)] * (2 * (P - 2))
        p0 += [20.0, np.log(2.0), np.log(var[0] / 20)] + [0.0] * (2 * (P - 2))
        # alpha
        bounds += [B_ALPHA[:2], (np.log(B_ALPHA[2]), np.log(B_ALPHA[3])), lv(var[1])] + [(-GMAX, GMAX)] * (2 * (P - 1))
        ga = [M[ia, j, 1] / M[ia, 1, 1] for j in range(P)]
        p0 += [fa, np.log(0.6), np.log(var[1] / 3), ga[0].real, ga[0].imag]
        for j in range(2, P):
            p0 += [ga[j].real, ga[j].imag]
        # backgrounds
        nL = P + P * (P - 1)
        Lb = [(np.log(np.sqrt(v) * 1e-3), np.log(np.sqrt(v) * 5)) for v in var]
        off = [(-5 * np.sqrt(var.max()), 5 * np.sqrt(var.max()))] * (P * (P - 1))
        bounds += [(np.log(B_BG[0]), np.log(B_BG[1]))] + Lb + off
        p0 += [np.log(2.0)] + Lparams(Lc)
        bounds += [(np.log(B_BG2[0]), np.log(B_BG2[1]))] + Lb + off
        p0 += [np.log(8.0)] + Lparams(Lc * 0.7)
        bounds += [(np.log(v * 1e-5), np.log(v)) for v in var]
        p0 += [np.log(v * 0.01) for v in var]
        lo, hi = np.array([b[0] for b in bounds]), np.array([b[1] for b in bounds])
        p0 = np.clip(np.array(p0, float), lo, hi)
        best = None
        for r_ in range(n_random + 1):
            start = p0 if r_ == 0 else np.clip(p0 + rng.normal(0, 0.3, len(p0)) * (hi - lo) / 6, lo, hi)
            r = minimize(obj, start, method="L-BFGS-B", bounds=bounds, options={"maxiter": 3000})
            if best is None or r.fun < best.fun:
                best = r
        self.p, self.th, self.whittle = best.x, self.unpack(best.x), best.fun
        return self

    # ------------------------------------------------------------------ time domain
    def _KH(self, c):
        t = self.tau
        k = sm_lag(c["mu"], c["sd"], 1.0, t)
        h, hn = hilbert_sm(c["mu"], c["sd"], 1.0, t), hilbert_sm(c["mu"], c["sd"], 1.0, -t)
        return toeplitz(k), toeplitz(h, hn)

    def build(self):
        P, th = self.P, self.th
        self.KH = {name: self._KH(th[name]) for name in ("mu", "beta", "alpha", "bg1", "bg2")}
        K = np.zeros((P * SEG, P * SEG))
        for name, (Kc, Hc) in self.KH.items():
            B = th[name]["B"]
            for p in range(P):
                for q in range(P):
                    K[p * SEG:(p + 1) * SEG, q * SEG:(q + 1) * SEG] += B[p, q].real * Kc + B[p, q].imag * Hc
        self.K = K
        return self

    def posterior(self, X, obs_c, chans):
        """Condition on C3 at obs_c and on every sample of the channels in chans (subset of 1..P-1)."""
        idx = [np.asarray(obs_c)] + [np.arange(SEG) + p * SEG for p in chans]
        self.idx = np.concatenate(idx)
        noise = np.concatenate([np.full(len(obs_c), self.th["noise"][0])] +
                               [np.full(SEG, self.th["noise"][p]) for p in chans])
        Kobs = self.K[np.ix_(self.idx, self.idx)] + np.diag(noise)
        y = np.concatenate([X[0][obs_c]] + [X[p] for p in chans])
        self.cf = cho_factor(Kobs, lower=True)
        self.av = cho_solve(self.cf, y)
        return self

    def predict_c(self, held):
        G = self.K[np.ix_(held, self.idx)]
        mean = G @ self.av
        var = np.diag(self.K[np.ix_(held, held)]) - np.einsum("ij,ji->i", G, cho_solve(self.cf, G.T)) + self.th["noise"][0]
        return mean, var

    def mu_xy(self):
        """Posterior of (M, HM), M the image of the mu component at C3."""
        P, B = self.P, self.th["mu"]["B"]
        Km, Hm = self.KH["mu"]
        GX = np.zeros((SEG, P * SEG))
        GY = np.zeros((SEG, P * SEG))
        for q in range(P):
            a, b = B[0, q].real, B[0, q].imag
            GX[:, q * SEG:(q + 1) * SEG] = a * Km + b * Hm
            GY[:, q * SEG:(q + 1) * SEG] = a * Hm - b * Km
        G = np.vstack([GX[:, self.idx], GY[:, self.idx]])
        v = B[0, 0].real
        prior = v * np.block([[Km, Hm.T], [Hm, Km]])
        mean = G @ self.av
        cov = prior - G @ cho_solve(self.cf, G.T)
        return mean, 0.5 * (cov + cov.T)

    # ------------------------------------------------------------------ theory
    def ambiguity(self, chans):
        """Fraction of mu power undetermined given C3 and the channels in chans (Prop. 6)."""
        f = np.linspace(0.05, FS / 2, 4000)
        S = self.spectral_matrix(f, self.th)
        sel = [0] + list(chans)
        Ss = S[:, sel][:, :, sel]
        m = self.th["mu"]
        sm = _gauss_psd(f, m["mu"], m["sd"], 1.0)
        c = sm[:, None] * m["B"][0, sel][None]                # cross-spectrum of M with the channels
        sol = np.linalg.solve(Ss, np.conj(c)[:, :, None])[:, :, 0]
        D = sm * m["B"][0, 0].real - np.einsum("fi,fi->f", c, sol).real
        return float(D.sum() / (sm * m["B"][0, 0].real).sum())
