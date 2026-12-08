# Mode Mixing as Posterior Uncertainty

**Dependent complex Gaussian processes for instantaneous amplitude and frequency**

Marta Campi, Dorota Toczydlowska, Isaiah T. Katz, Gareth W. Peters
Submitted to *IEEE Transactions on Signal Processing*, 2026.

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

---

## In one paragraph

A real signal does not determine its instantaneous amplitude and frequency, and for a sum of oscillations even the split into components is not unique. The Hilbert transform, empirical mode decomposition and synchrosqueezing resolve this by convention and return a single answer. We model each component as the real part of a complex Gaussian process whose imaginary part completes it in quadrature, and let the components be dependent. The posterior then says, frequency by frequency, **how much of each component the data leave undetermined**: mode mixing becomes posterior uncertainty, and the amplitude and frequency bands widen exactly where the decomposition is ambiguous.

## Main results

- **Circularity forces analyticity.** Under circular symmetry, a process that is analytic in expectation is analytic almost surely, so any uncertainty about the quadrature requires a non-circular model.
- **A measure of separation ambiguity.** Given the sum, the posterior mean is the Wiener estimate and the posterior covariance density D(ω) measures what remains undetermined. Under the spectral model, the components are recovered exactly where the cross-spectral matrix has rank one; for two components the ambiguity depends on the coherence and on the phase of their coupling.
- **More sensors, less ambiguity.** One channel cannot identify dependence between components; the measure extends to several channels and quantifies what a reference channel adds.
- **Two sources of uncertainty.** The posterior variance of each analytic component splits into a decomposition term and a quadrature term.

<p align="center">
  <img src="docs/fig_exp_a.png" width="720" alt="Posterior error spectrum against theory"><br>
  <em>The posterior error spectrum (dots) matches the theoretical ambiguity D(ω) (lines) for three coherences between two overlapping components.</em>
</p>

On public EEG, adding an occipital reference to C3, with the prior held fixed, narrows the 95% amplitude bands of an injected oscillation about threefold while keeping coverage, and changes the uncertainty of the movement-related mu desynchronization.

<p align="center">
  <img src="docs/fig_exp_e.png" width="900" alt="Two-channel EEG results"><br>
  <em>Two electrodes: coherence with the occipital channel, held-out prediction, an injected oscillation under real alpha leakage, and the ERD per subject.</em>
</p>

## Repository

| Folder | Content |
|---|---|
| `paper/` | LaTeX source of the paper (`main_tsp.tex`), the Supplementary Material (`supplementary.tex`), bibliography and figures |
| `code/` | Model, experiments and stored results; every number in the paper is written by a script to `code/results/` |
| `docs/` | Figures for this page |

The experiments and the paper sections they reproduce:

| Experiment | What it shows | Script | Paper |
|---|---|---|---|
| A | Ambiguity, theory against simulation | `exp_a_formula.py` | VII-A, Fig. 1 |
| B | Two tones, against EMD, least squares, SST and the probabilistic filter bank | `exp_b_two_tones.py`, `exp_g_baselines.py B` | VII-B, S1 |
| C | Bedrosian violations and the quadrature residual | `exp_c_bedrosian.py`, `exp_g_baselines.py C` | VII-C, S1 |
| D | One EEG electrode: ambiguity of the mu rhythm | `exp_d1_eeg_real.py`, `exp_d2_eeg_injected.py` | VII-D |
| E | Two and three electrodes, injected oscillation, ERD | `exp_e1_*` to `exp_e4_*` | VII-E |
| Checks | Robustness, bootstrap, prior sensitivity, hyperparameters, timing | `exp_e2_robust.py`, `exp_e3_bootstrap.py`, `exp_h_sensitivity.py`, `exp_i_timing_ifbands.py`, `mc_standard_errors.py` | VII-E, S2 to S6 |

See [`code/README.md`](code/README.md) for every script, its run time and the order in which to run them.

## Quick start

```bash
git clone https://github.com/mcampi111/dependent-complex-gp.git
cd dependent-complex-gp/code
pip install numpy scipy matplotlib EMD-signal mne ssqueezepy
python exp_a_formula.py        # about 10 s, writes results/ and Fig. 1
```

Experiments A to C use synthetic signals and need nothing else. Experiments D and E use the public [EEG Motor Movement/Imagery dataset](https://physionet.org/content/eegmmidb/1.0.0/) (PhysioNet); the files to download and where to put them are listed in `code/README.md`.

## Citation

If you use this code, please cite:

```bibtex
@article{Campi2026ModeMixing,
  author  = {Campi, Marta and Toczydlowska, Dorota and Katz, Isaiah T. and Peters, Gareth W.},
  title   = {Mode Mixing as Posterior Uncertainty: Dependent Complex {G}aussian Processes for Instantaneous Amplitude and Frequency},
  journal = {Submitted to IEEE Transactions on Signal Processing},
  year    = {2026}
}
```

## License and contact

Code released under the MIT License (see [`LICENSE`](LICENSE)). The EEG data are not redistributed here and remain under the PhysioNet license.

Questions and issues: open a GitHub issue or write to Marta Campi (marta.campi@uzh.ch).
