"""ADDICT and W-ADDICT for continuous signals (not convolutional).

ADDICT:   Pilastre et al., Signal Processing 168, 2020 (Eq. 8, Algorithm 1).
W-ADDICT: Pilastre et al., GRETSI 2019 (Eq. 2 and Section 2.3).

Each window of w samples is stacked over the P signals into one column y:
    min over x, e of  1/2 ||y - Phi x - e||^2 + a ||x||_1 + b sum_p w_p ||e_p||_2
ADDICT uses w_p = 1.

Shapes: P signals, K windows, L atoms, w window size.
    W, E : (P*w, K)    stacked windows, anomaly
    Phi  : (P*w, L)    dictionary, one stacked normal window per column
    Z    : (L, K)      sparse coefficients
"""

import numpy as np

from solver import soft_threshold


def make_windows(S, w, step):
    """Cut S (P, N) into windows starting every step samples, stacked over signals.

    Return shape (P*w, K). An incomplete window at the end is dropped.
    """
    windows = np.lib.stride_tricks.sliding_window_view(S, w, axis=1)[:, ::step]
    P, K, _ = windows.shape
    return windows.transpose(0, 2, 1).reshape(P * w, K)


def correlation_weights(S, R, alpha):
    """Weights 1 / ((1 + alpha) - c)^2, with c the correlation of S and R.

    c is computed over the last axis, which is kept with size 1. A poor
    reconstruction R gives a small weight, so an anomaly is accepted more easily.
    If S or R is constant, c is undefined and the weight is 1 (no weighting).
    """
    S = S - S.mean(axis=-1, keepdims=True)
    R = R - R.mean(axis=-1, keepdims=True)
    product = np.sum(S * R, axis=-1, keepdims=True)
    norms = (np.linalg.norm(S, axis=-1, keepdims=True)
             * np.linalg.norm(R, axis=-1, keepdims=True))
    defined = norms > 1e-12
    c = np.where(defined, product / np.where(defined, norms, 1), alpha)
    return 1 / np.maximum((1 + alpha - c) ** 2, 1e-12)


def solve_addict(W, Phi, P, a, b, alpha=None, rho=1.0, max_iter=500, tol=1e-4):
    """Code every window of W and return (Z, E).

    alpha=None is ADDICT. A number in (-1, 1) is W-ADDICT, whose weights are
    updated at every iteration, for each window and signal.
    rho stays fixed, whereas Algorithm 1 increases it at every iteration.
    """
    L, K = Phi.shape[1], W.shape[1]
    Z = np.zeros((L, K))
    U = np.zeros((L, K))
    E = np.zeros(W.shape)
    inverse = np.linalg.inv(Phi.T @ Phi + rho * np.eye(L))
    by_signal = (P, -1, K)

    for _ in range(max_iter):
        Z_old = Z
        X = inverse @ (Phi.T @ (W - E) + rho * (Z - U))
        Z = soft_threshold(X + U, a / rho)

        R = Phi @ X
        q = (W - R).reshape(by_signal)
        threshold = b
        if alpha is not None:
            weights = correlation_weights(
                np.moveaxis(W.reshape(by_signal), 1, -1),
                np.moveaxis(R.reshape(by_signal), 1, -1), alpha)
            threshold = b * np.moveaxis(weights, -1, 1)
        norm = np.linalg.norm(q, axis=1, keepdims=True)
        E = (np.maximum(0, 1 - threshold / np.maximum(norm, 1e-12)) * q).reshape(W.shape)

        U = U + X - Z
        if np.linalg.norm(X - Z) < tol and rho * np.linalg.norm(Z - Z_old) < tol:
            break
    return Z, E


def addict_scores(E):
    """Return one score per window: the norm of its anomaly signal."""
    return np.linalg.norm(E, axis=0)
