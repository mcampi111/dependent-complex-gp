# Dependent complex Gaussian processes: simulation code

Code for the experiments of "When Are Instantaneous Amplitude and Frequency Determined by the Data? Dependent Complex Gaussian Processes for Multicomponent Signals".

Experiments A to C use synthetic signals. Experiment D uses the public EEG Motor Movement/Imagery dataset (PhysioNet, eegmmidb 1.0.0).

## Requirements

Python 3.10 or later with `numpy`, `scipy`, `matplotlib`, `EMD-signal` (imported as `PyEMD`) and `mne`:

```
pip install numpy scipy matplotlib EMD-signal mne
```

## EEG data

Download the eyes-open resting runs `S001R01.edf` to `S010R01.edf` from https://physionet.org/content/eegmmidb/1.0.0/ and place them in `data/eegmmidb/` at the repository root (this folder is not version-controlled).

## Files

- `cgp_core.py`: kernels from cross-spectra, Hilbert transforms of kernels, posterior of components and of their quadrature completions, posterior samples of the instantaneous amplitude.
- `exp_a_formula.py`: decomposition ambiguity, theory against simulation (Section VII-A, Fig. 1). About 10 s.
- `exp_b_two_tones.py`: two tones against EMD (Section VII-B, Fig. 2). About 20 min. Run with argument `fine` for the grid near the resolution limit (about 15 min), then `plot_exp_b_fine.py` for Fig. 3.
- `exp_c_bedrosian.py`: Bedrosian violations and the quadrature residual (Section VII-C, Fig. 4). About 10 min.
- `eeg_common.py`: EEG loading (C3 Laplacian), spectral-mixture model with Whittle hyperparameter fitting, posterior of components.
- `exp_d1_eeg_real.py`: resting EEG, held-out predictive check and mu decomposition ambiguity (Section VII-D). About 1 min.
- `exp_d2_eeg_injected.py`: oscillation injected into real EEG, against band-pass filtering and the Hilbert transform (Section VII-D). About 8 min.
- `plot_exp_d.py`: Fig. 5 from the results of D1 and D2.

Each script writes a JSON summary with every number quoted in the paper, a `.npz` file with the raw results and the figure (PDF and PNG) to `results/`.

```
python exp_a_formula.py
python exp_b_two_tones.py
python exp_b_two_tones.py fine
python plot_exp_b_fine.py
python exp_c_bedrosian.py
python exp_d1_eeg_real.py
python exp_d2_eeg_injected.py
python plot_exp_d.py
```

Random seeds are fixed in each script.
