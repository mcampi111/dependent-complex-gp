"""Shared routines for the EEG experiments (EEG Motor Movement/Imagery, PhysioNet).

Signal: small Laplacian at C3 (C3 minus the mean of C5, C1, FC3, CP3), from the
eyes-open resting run R01, band-limited to 1-35 Hz and decimated to 80 Hz.
Model: a sum of independent spectral-mixture components (background, optional
target band, mu, beta) plus white noise, hyperparameters by maximum marginal
likelihood on the observed samples of each 4 s segment.
"""
from pathlib import Path

import numpy as np
import mne
from scipy.linalg import toeplitz, cho_factor, cho_solve
from scipy.optimize import minimize
from scipy.signal import butter, sosfiltfilt, decimate

FS = 80.0
SEG = 320  # 4 s
DATA = Path(__file__).resolve().parent.parent / "data" / "eegmmidb"
SUBJECTS = [f"S{i:03d}" for i in range(1, 11)]

# component bounds in Hz: (centre lo, centre hi, sd lo, sd hi)
BOUNDS = {
    "background": (0.0, 0.0, 0.5, 10.0),
    "target": (4.0, 7.0, 0.05, 1.5),
    "mu": (7.0, 13.5, 0.05, 1.5),
    "beta": (14.0, 30.0, 0.2, 6.0),
}


def load_c3_laplacian(subject):
    raw = mne.io.read_raw_edf(DATA / f"{subject}R01.edf", preload=True, verbose=False)
    d = raw.get_data() * 1e6
    ch = raw.ch_names
    g = lambda n: d[ch.index(n)]
    lap = g("C3..") - 0.25 * (g("C5..") + g("C1..") + g("Fc3.") + g("Cp3."))
    sos = butter(4, [1.0, 35.0], btype="band", fs=160.0, output="sos")
    lap = sosfiltfilt(sos, lap)
    return decimate(lap, 2, zero_phase=True)


def segments(x, n_seg, skip=1.0):
    start = int(skip * FS)
    out = []
    for k in range(n_seg):
        s = x[start + k * SEG: start + (k + 1) * SEG]
        if len(s) == SEG:
            out.append(s - s.mean())
    return out


def sm_lag(mu_hz, sd_hz, var, tau):
    mu, sd = mu_hz / FS, sd_hz / FS
    env = var * np.exp(-2 * np.pi ** 2 * sd ** 2 * tau ** 2)
    return env * np.cos(2 * np.pi * mu * tau)


class SMModel:
    def __init__(self, names):
        self.names = names
        self.tau = np.arange(SEG)

    def unpack(self, p):
        comps = []
        for j, n in enumerate(self.names):
            mu, lsd, lvar = p[3 * j: 3 * j + 3]
            comps.append((mu, np.exp(lsd), np.exp(lvar)))
        return comps, np.exp(p[-1])

    def K_full(self, comps):
        return [toeplitz(sm_lag(m, s, v, self.tau)) for (m, s, v) in comps]

    def nll(self, p, x, obs):
        comps, noise = self.unpack(p)
        k = sum(sm_lag(m, s, v, self.tau) for (m, s, v) in comps)
        K = toeplitz(k)[np.ix_(obs, obs)] + noise * np.eye(len(obs))
        try:
            cf = cho_factor(K, lower=True)
        except np.linalg.LinAlgError:
            return 1e10
        return 0.5 * x[obs] @ cho_solve(cf, x[obs]) + np.log(np.diag(cf[0])).sum()

    def fit(self, x, obs, n_random=1, rng=None):
        rng = rng or np.random.default_rng(0)
        f = np.fft.rfftfreq(SEG, 1 / FS)
        xx = np.zeros(SEG)
        xx[obs] = x[obs]
        P = np.abs(np.fft.rfft(xx * np.hanning(SEG))) ** 2
        var0 = x[obs].var()
        bounds, starts = [], [[], []]
        for n in self.names:
            lo, hi, slo, shi = BOUNDS[n]
            bounds += [(lo, hi), (np.log(slo), np.log(shi)), (np.log(var0 * 1e-4), np.log(var0 * 10))]
            sel = (f >= lo) & (f <= hi)
            peak = f[sel][np.argmax(P[sel])] if sel.any() else 0.5 * (lo + hi)
            sd0 = np.sqrt(slo * shi)
            starts[0] += [peak, np.log(sd0), np.log(var0 / len(self.names))]
            starts[1] += [0.5 * (lo + hi), np.log(sd0), np.log(var0 / len(self.names))]
        bounds.append((np.log(var0 * 1e-5), np.log(var0)))
        starts = [s + [np.log(var0 * 0.05)] for s in starts]
        for _ in range(n_random):
            s = []
            for n in self.names:
                lo, hi, slo, shi = BOUNDS[n]
                s += [rng.uniform(lo, hi), np.log(rng.uniform(slo, shi)),
                      np.log(var0 / len(self.names))]
            starts.append(s + [np.log(var0 * 0.05)])
        best = None
        for p0 in starts:
            r = minimize(self.nll, np.array(p0), args=(x, obs), method="L-BFGS-B",
                         bounds=bounds, options={"maxiter": 200})
            if best is None or r.fun < best.fun:
                best = r
        self.p = best.x
        self.comps, self.noise = self.unpack(best.x)
        return self

    def fit_whittle(self, x_train, n_random=4, rng=None):
        """Hyperparameters from the Welch spectrum of a training stretch (Whittle likelihood)."""
        from scipy.signal import welch
        rng = rng or np.random.default_rng(0)
        f, P = welch(x_train, fs=FS, nperseg=SEG)
        sel = (f > 0.5) & (f < 36)
        f, P = f[sel], P[sel]
        var0 = x_train.var()

        def model_psd(p):
            comps, noise = self.unpack(p)
            S = np.zeros_like(f)
            for (mu, sd, var) in comps:
                g = lambda c: np.exp(-0.5 * ((f - c) / sd) ** 2) / (np.sqrt(2 * np.pi) * sd)
                S += var * (g(mu) + g(-mu))
            return S + 2 * noise / FS

        def whittle(p):
            S = model_psd(p)
            return np.sum(np.log(S) + P / S)

        bounds = []
        for n in self.names:
            lo, hi, slo, shi = BOUNDS[n]
            bounds += [(lo, hi), (np.log(slo), np.log(shi)), (np.log(var0 * 1e-4), np.log(var0 * 10))]
        bounds.append((np.log(var0 * 1e-5), np.log(var0)))
        best = None
        for r_ in range(n_random + 1):
            p0 = []
            for n in self.names:
                lo, hi, slo, shi = BOUNDS[n]
                c = 0.5 * (lo + hi) if r_ == 0 else rng.uniform(lo, hi)
                if r_ == 0 and hi > lo:
                    band = (f >= lo) & (f <= hi)
                    c = f[band][np.argmax(P[band] * f[band])]
                sdv = np.sqrt(slo * shi) if r_ == 0 else rng.uniform(slo, shi)
                p0 += [c, np.log(sdv), np.log(var0 / len(self.names))]
            p0.append(np.log(var0 * 0.01))
            r = minimize(whittle, np.array(p0), method="L-BFGS-B", bounds=bounds,
                         options={"maxiter": 500})
            if best is None or r.fun < best.fun:
                best = r
        self.p = best.x
        self.comps, self.noise = self.unpack(best.x)
        self.fit_freq, self.fit_psd, self.fit_model = f, P, model_psd(best.x)
        return self

    def posterior(self, x, obs):
        Ks = self.K_full(self.comps)
        Kall = sum(Ks)
        Koo = Kall[np.ix_(obs, obs)] + self.noise * np.eye(len(obs))
        self.cf = cho_factor(Koo, lower=True)
        self.alpha = cho_solve(self.cf, x[obs])
        self.Ks, self.Kall = Ks, Kall
        return self

    def predict_x(self, idx, obs):
        Kgo = self.Kall[np.ix_(idx, obs)]
        mean = Kgo @ self.alpha
        var = np.diag(self.Kall[np.ix_(idx, idx)]) - np.einsum(
            "ij,ji->i", Kgo, cho_solve(self.cf, Kgo.T)) + self.noise
        return mean, var

    def component_xy(self, name, obs):
        """Posterior mean and covariance of (X_m, Y_m) on the full grid."""
        j = self.names.index(name)
        mu, sd, var = self.comps[j]
        Km = self.Ks[j]
        h = hilbert_sm(mu, sd, var, self.tau)
        hn = hilbert_sm(mu, sd, var, -self.tau)
        Hm = toeplitz(h, hn)
        G = np.vstack([Km[:, obs], Hm[:, obs]])
        mean = G @ self.alpha
        prior = np.block([[Km, Hm.T], [Hm, Km]])
        cov = prior - G @ cho_solve(self.cf, G.T)
        return mean, 0.5 * (cov + cov.T)


def hilbert_sm(mu_hz, sd_hz, var, tau):
    """Exact Hilbert transform of the spectral-mixture kernel by numerical integration."""
    w = np.linspace(-0.5, 0.5, 8193)[:-1]
    dw = w[1] - w[0]
    mu, sd = mu_hz / FS, sd_hz / FS
    g = lambda c: np.exp(-0.5 * ((w - c) / sd) ** 2) / (np.sqrt(2 * np.pi) * sd)
    s = var * 0.5 * (g(mu) + g(-mu))
    e = np.exp(2j * np.pi * np.outer(tau, w))
    return np.real(e @ (-1j * np.sign(w) * s)) * dw


def sample_xy(mean, cov, n, rng):
    w, V = np.linalg.eigh(cov)
    w = np.clip(w, 0, None)
    z = rng.standard_normal((len(mean), n))
    return mean[:, None] + V @ (np.sqrt(w)[:, None] * z)


def amp_if_from_draws(draws):
    N = draws.shape[0] // 2
    X, Y = draws[:N], draws[N:]
    amp = np.sqrt(X ** 2 + Y ** 2)
    ph = np.unwrap(np.arctan2(Y, X), axis=0)
    inst_f = np.gradient(ph, axis=0) * FS / (2 * np.pi)
    return amp, inst_f


def ambiguity_fraction(comps, noise, name, names):
    """Fraction of a component's power left undetermined by the sum (Prop. 4, independent prior)."""
    w = np.linspace(-FS / 2, FS / 2, 4097)[:-1]
    dens = []
    for (mu, sd, var) in comps:
        g = lambda c: np.exp(-0.5 * ((w - c) / sd) ** 2) / (np.sqrt(2 * np.pi) * sd)
        dens.append(var * 0.5 * (g(mu) + g(-mu)))
    j = names.index(name)
    Sm = dens[j]
    St = sum(dens) + noise / FS
    D = Sm - Sm ** 2 / St
    return float(D.sum() / Sm.sum())
