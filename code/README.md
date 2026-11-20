# Dependent complex Gaussian processes: simulation code

Code for the experiments of "When Are Instantaneous Amplitude and Frequency Determined by the Data? Dependent Complex Gaussian Processes for Multicomponent Signals".

All signals are synthetic; no external data are needed.

## Requirements

Python 3.10 or later with `numpy`, `scipy`, `matplotlib` and `EMD-signal` (imported as `PyEMD`):

```
pip install numpy scipy matplotlib EMD-signal
```

## Files

- `cgp_core.py`: kernels from cross-spectra, Hilbert transforms of kernels, posterior of components and of their quadrature completions, posterior samples of the instantaneous amplitude.
- `exp_a_formula.py`: decomposition ambiguity, theory against simulation (Section VII-A, Fig. 1). About 10 s.
- `exp_b_two_tones.py`: two tones against EMD (Section VII-B, Fig. 2). About 20 min. Run with argument `fine` for the grid near the resolution limit (about 15 min), then `plot_exp_b_fine.py` for Fig. 3.
- `exp_c_bedrosian.py`: Bedrosian violations and the quadrature residual (Section VII-C, Fig. 4). About 10 min.

Each script writes a JSON summary with every number quoted in the paper, a `.npz` file with the raw results and the figure (PDF and PNG) to `results/`.

```
python exp_a_formula.py
python exp_b_two_tones.py
python exp_b_two_tones.py fine
python plot_exp_b_fine.py
python exp_c_bedrosian.py
```

Random seeds are fixed in each script.
