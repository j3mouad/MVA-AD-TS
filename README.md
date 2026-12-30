# Anomaly detection in mixed time series (C-ADDICT)

A two-person MVA project implementing C-ADDICT, from *Anomaly Detection in Mixed
Time-Series Using a Convolutional Sparse Representation with Application to
Spacecraft Health Monitoring* (Pilastre et al., ICASSP 2020).

## Idea

Each signal is modelled as a sum of learned filters convolved with sparse
activations, plus an anomaly term and noise:

    signal_p = sum_m d_{m,p} * x_m + e_p + noise

All signals share the same activations. If the usual relationship between signals
breaks, the shared activations can't explain it, so it shows up in the anomaly
term `e`. This lets the method detect anomalies within one signal and between signals.

## Status

No code yet. The first step is the activation (X) update of the detection solver,
with its test.

## Plan

1. Implement the paper.
2. Apply it to two-lead ECG (MIT-BIH Arrhythmia).
3. Add W-ADDICT-style weights.

The work is split in two:

- **Person A:** detection solver, scoring and threshold, then the weights.
- **Person B:** dictionary learning, data loading, ROC/AUC, one-class SVM baseline,
  then the ECG experiments.

## Not in the repo

`.gitignore` keeps these out of git:

- **The paper** (`icassp20.pdf`): keep a local copy, don't publish it.
- **Datasets and results** (`data/`, `results/`, `*.npy`, `*.npz`, `*.pkl`):
  download or regenerate them locally.
- Virtual environments, caches, secrets and editor settings.

[CLAUDE.md](CLAUDE.md) has the detailed notes: algorithm, array shapes and tests.
