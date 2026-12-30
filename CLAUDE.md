# C-ADDICT project: Person A (detection solver)

## Context
Two-person project implementing "Anomaly Detection in Mixed Time-Series Using a
Convolutional Sparse Representation with Application to Spacecraft Health
Monitoring" (Pilastre et al., ICASSP 2020). The paper PDF should be in this folder.

- **Me (Person A):** detection solver (Eqs. 10-16), scoring and threshold. Later: weights.
- **My friend (Person B):** dictionary learning (Eqs. 17-19), data loading, ROC/AUC,
  one-class SVM baseline. Later: ECG experiments. B needs my solver with E = 0.

Suggested plan (not final): implement the paper, apply it to two-lead ECG
(MIT-BIH Arrhythmia), then add W-ADDICT-style weights.

## How to help me
I'm learning this, so explain the maths when it comes up. Before writing the
solver updates, ask whether I want to write them myself and have you check them.

## Model (Eq. 6)
signal_p = sum_m d_{m,p} * x_m + e_p + noise   (* is convolution)

Activations are shared across the P signals, NOT across the K time windows.
A broken relationship between signals can't be explained by shared activations,
so it ends up in e.

## Array shapes (proposed, to agree with Person B)
| Array | Shape | Meaning |
|---|---|---|
| S, E | (P, N) | signals, anomaly |
| D | (P, M, L) | filters |
| X, U | (P, M, N) | per-signal activations, scaled dual |
| Y | (M, N) | shared activations |

P signals, M filters, L filter length, N samples, w window size (N a multiple of w).
Scale signals by the min/max of the TRAINING data (Section 3.4).

## Algorithm: start at zero, repeat
1. **X (Eq. 16):** zero-pad filters to N, FFT. With r = s - e, z = Y - U, per signal
   and frequency (d, x, z are length-M vectors):
   x = z + conj(d) * (r - d^T z) / (rho + ||d||^2)
   d^T is a plain transpose (no conjugate). Vectorize over signals and frequencies.
2. **Y (Eq. 14):** soft_threshold(mean over p of (X + U), lambda / rho)
3. **E (Eq. 15):** residual s - D X, cut into windows of w per signal. Multiply each
   window by max(0, 1 - beta / norm); exactly zero if norm <= beta.
4. **U (Eq. 13):** U = U + X - Y

Stop when both ||X - Y|| and rho * ||Y - Y_old|| are small. Stopping early hides
multivariate anomalies, because the copies of X have not agreed yet.

**Score:** cut E into windows of 50, take the norm across all signals, flag if above
the threshold.

**Lambda convention:** lambda/rho in Eq. 14 matches Eq. 6 (penalty summed over P).
Eq. 9 as written gives lambda/(P*rho). We use the Eq. 6 convention.

## Build order and tests
1. X update alone: match np.linalg.solve on a tiny problem to about 1e-10.
2. Loop with E = 0: reconstruct signals made from known filters and activations.
   Hand this version to Person B.
3. Add E: plant a univariate anomaly (a bump in one signal) and detect it.
4. Plant a multivariate anomaly: remove one signal's half of a filter pair. The shared
   version should flag it; coding each signal separately should miss it. Report figure.

Optional cross-check: SPORCO's MultiDictConvBPDN (Python) fits one set of activations
to several dictionaries and signals.

## Paper settings
M = 100 filters per signal, L = 100, w = 200, scoring windows of 50.
Lambda = 0.01 for training; test lambda and beta chosen by grid search.

## Watch for
- Memory: 30 min of two-lead ECG at 360 Hz with M = 100 is about 1 GB per X-sized
  float64 array. Work in chunks.
- FFT convolution wraps around: pad chunks and ignore scores near the ends.
- Beta: start just above most window norms of s - D X on normal data.
- MIT-BIH: skip paced records 102, 104, 107, 217, and 114 (leads swapped) at first.
- An early but normal-shaped beat may be missed, since the model is shift-invariant.

## Later: weights (W-ADDICT)
Only the E update changes: the threshold for signal p becomes beta * w_p, where
w_p = 1 / ((1 + alpha) - c_p)^2, c_p is the correlation between signal p and its
reconstruction, and alpha is in (-1, 1).

## Status
No code written yet. Next step: the X update and its test.
