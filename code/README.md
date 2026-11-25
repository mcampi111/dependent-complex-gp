# Dependent complex Gaussian processes: simulation code

Code for the experiments of "Mode Mixing as Posterior Uncertainty: Dependent Complex Gaussian Processes for Instantaneous Amplitude and Frequency".

Experiments A to C use synthetic signals. Experiments D (one electrode) and E (two electrodes) use the public EEG Motor Movement/Imagery dataset (PhysioNet, eegmmidb 1.0.0).

## Requirements

Python 3.10 or later with `numpy`, `scipy`, `matplotlib`, `EMD-signal` (imported as `PyEMD`), `mne` and `ssqueezepy`:

```
pip install numpy scipy matplotlib EMD-signal mne ssqueezepy
```

## EEG data

From https://physionet.org/content/eegmmidb/1.0.0/ download, for subjects S001 to S010, run R01 (eyes-open rest, Experiment D), run R02 (eyes-closed rest) and runs R03, R07 and R11 (real fist movement) (Experiment E), for example `S001R01.edf`, `S001R02.edf`, `S001R03.edf`. Place all files in `data/eegmmidb/` at the repository root (this folder is not version-controlled).

## Files

- `cgp_core.py`: kernels from cross-spectra, Hilbert transforms of kernels, posterior of components and of their quadrature completions, posterior samples of the instantaneous amplitude.
- `exp_a_formula.py`: decomposition ambiguity, theory against simulation (Section VII-A, Fig. 1). About 10 s.
- `exp_b_two_tones.py`: two tones against EMD and against a joint least-squares fit of two sinusoids with unknown frequencies (Section VII-B, Fig. 2). About 25 min. Run with argument `fine` for the grid near the resolution limit (about 20 min), then `plot_exp_b_fine.py` for Fig. 3.
- `exp_b_modulated.py`: the same comparison with amplitude- and frequency-modulated tones, where the sinusoidal model is misspecified (Section VII-B). About 10 min.
- `exp_b_hyper.py`, `exp_b_tempered.py`: below one cycle per window, hyperparameters sampled by parallel-tempering MCMC instead of plugged in (Section VII-B). `exp_b_hyper.py` provides the local optima; run `python exp_b_tempered.py 0` and `python exp_b_tempered.py 1` (two halves, about 30 min each) and merge the two JSON files.
- `exp_c_bedrosian.py`: Bedrosian violations and the quadrature residual (Section VII-C, Fig. 4). About 10 min.
- `eeg_common.py`: EEG loading (C3 Laplacian), spectral-mixture model with Whittle hyperparameter fitting, posterior of components.
- `exp_d1_eeg_real.py`: resting EEG, held-out predictive check and mu decomposition ambiguity (Section VII-D). About 1 min.
- `exp_d2_eeg_injected.py`: oscillation injected into real EEG, against band-pass filtering and the Hilbert transform (Section VII-D). About 8 min.
- `plot_exp_d.py`: Fig. 5 from the results of D1 and D2.
- `eeg_twochannel.py`: two-channel model (monopolar C3 and the occipital mean of O1, Oz, O2): mu and beta at C3, occipital alpha with a complex gain into C3, two background components with complex coherence between channels; multivariate Whittle fitting on the Welch cross-spectral matrix, exact joint posterior, multichannel ambiguity (Proposition 6, Corollary 3), epoch-level power of the mu component.
- `exp_e1_twochannel_rest.py`: eyes-closed rest (R02), same hyperparameters conditioned on C3 alone or on C3 and O: held-out prediction, mu ambiguity, amplitude band width (Section VII-E). About 5 min.
- `exp_e2_twochannel_injected.py`: known oscillation under real occipital alpha leakage, against the one-channel GP, band-pass and Hilbert, regression on O, EMD and multivariate EMD (Section VII-E). Needs the E1 summary. About 15 min.
- `exp_e3_erd.py`: mu desynchronization during right-fist movement (runs R03, R07 and R11 pooled), condition-level posterior of the power change, against band power on C3, after regression on O and on the Laplacian (Section VII-E). About 100 min.
- `exp_e2_robust.py`: E2 at leakage 1:4 with the reference assumptions broken, target leaking into O and target coupled to the alpha rhythm (Section VII-E). About 40 min.
- `exp_e3_bootstrap.py`: iid and moving-block bootstrap of the ERD and lag-1 dependence of per-block power, from the block likelihoods saved by `exp_e3_erd.py` (Section VII-E). Seconds.
- `baselines.py`: synchrosqueezing (ssqueezepy) and the probabilistic filter bank of Turner and Sahani (2014).
- `exp_g_baselines.py B|C|E2`: SST and PFB on the realisations of Experiments B, C and E2, replaying their random streams (Supplementary S1). B about 20 min, C 5 min, E2 50 min.
- `exp_h_sensitivity.py E2|ERD`: alternative mu priors for E2 and the ERD, and propagation of hyperparameter uncertainty in the ERD by per-run refits (Supplementary S2, S3). E2 about 25 min, ERD about 3 h.
- `exp_i_timing_ifbands.py`: wall-clock costs of fit and posterior, and width of instantaneous-frequency bands against amplitude in E2 (Section VII-E). About 15 min.
- `make_supplement.py`: writes `paper/supplementary.tex` from the stored results.
- `mc_standard_errors.py`: Monte Carlo standard errors of the coverage figures of B, C and E2. Seconds.
- `plot_exp_e.py`: Fig. 6 from the results of E1 to E3.
- `memd.py`: multivariate EMD (Rehman and Mandic, 2010), used as a baseline in E2.
- `eeg_multichannel.py`: P-channel model (C3, O and further references) with a Hermitian coefficient matrix per component; reduces to the two-channel model for P = 2.
- `exp_e4_threechannel.py`: C3, occipital and frontal (Fp1, Fpz, Fp2) channels; posterior given subsets of channels with the same hyperparameters (Section VII-E, Table I). About 7 min.
- `exp_f_bicoherence.py`: test of the second-order scope, bicoherence of C3 at the mu rhythm against phase-randomized surrogates (Section VIII). About 10 min.

Each script writes a JSON summary with every number quoted in the paper, a `.npz` file with the raw results and the figure (PDF and PNG) to `results/`.

```
python exp_a_formula.py
python exp_b_two_tones.py
python exp_b_two_tones.py fine
python exp_b_modulated.py
python plot_exp_b_fine.py
python exp_c_bedrosian.py
python exp_d1_eeg_real.py
python exp_d2_eeg_injected.py
python plot_exp_d.py
python exp_e1_twochannel_rest.py
python exp_e2_twochannel_injected.py
python exp_e3_erd.py
python exp_e3_bootstrap.py
python exp_e2_robust.py
python mc_standard_errors.py
python exp_g_baselines.py B; python exp_g_baselines.py C; python exp_g_baselines.py E2
python exp_h_sensitivity.py E2; python exp_h_sensitivity.py ERD
python make_supplement.py
python exp_e4_threechannel.py
python plot_exp_e.py
```

Random seeds are fixed in each script.
