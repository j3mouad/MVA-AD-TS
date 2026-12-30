"""C-ADDICT detection solver. Equation numbers refer to the paper.

Shapes: P signals, M filters, L filter length, N samples, w window size.
    S, E : (P, N)      signals, anomaly
    D    : (P, M, L)   filters
    X, U : (P, M, N)   per-signal activations, scaled dual
    Y    : (M, N)      shared activations
"""

import numpy as np


def soft_threshold(V, threshold):
    """Shrink every entry of V towards zero by threshold."""
    return np.maximum(0, np.abs(V)- threshold)*np.sign(V)


def reconstruct(D, X):
    """Return D X, shape (P, N): each signal's filters convolved with X.

    X is (P, M, N), or (M, N) for shared activations.
    """
    N = X.shape[-1]
    D_fft = np.fft.rfft(D,n=N)
    X_fft = np.fft.rfft(X,n=N)
    product = D_fft*X_fft
    return np.fft.irfft(np.sum(product,axis =1), n=N)


def update_x(S, E, D, Y, U, rho):
    """X step (Eq. 16), solved per signal and frequency. Return X."""
    N = Y.shape[-1]
    z_fft = np.fft.rfft(Y-U, n=N)
    d_fft = np.fft.rfft(D,n=N)
    r_fft = np.fft.rfft(S-E)
    x_fft = z_fft + np.conj(d_fft)*(((r_fft - np.sum(d_fft*z_fft,axis=1))/(rho + np.linalg.norm(d_fft,axis=1)**2))[:,None,:])
    return np.fft.irfft(x_fft,n=N)


def update_y(X, U, lam, rho):
    """Y step (Eq. 14): soft-threshold the mean of X + U over signals. Return Y."""

    return soft_threshold(np.mean(X+U,axis=0),lam/rho)


def update_e(S, D, X, beta, w):
    """E step (Eq. 15): shrink each window of the residual S - D X. Return E."""
    q = S - reconstruct(D,X)
    q_window = q.reshape(q.shape[0],-1,w)
    norm = np.linalg.norm(q_window, axis=-1, keepdims= True)
    e_window = np.maximum(0,1-beta/(np.maximum(1e-12,norm)))*q_window
    return e_window.reshape(S.shape)
    


def update_u(U, X, Y):
    """U step (Eq. 13). Return the new U."""
    return U + X - Y


def solve(S, D, lam, rho, beta=None, w=200, max_iter=500, tol=1e-4):
    """Repeat the X, Y, E, U steps until convergence. Return (Y, E).

    beta=None keeps E = 0, which is the version dictionary learning needs.
    """
    p,m,_ = D.shape
    N = S.shape[-1]
    Y = np.zeros((m,N))
    U = np.zeros((p,m,N))
    E = np.zeros((p,N))
    for _ in range(max_iter):
        Y_old = Y.copy()
        X = update_x(S,E,D,Y,U,rho)
        Y = update_y(X,U,lam,rho)
        if beta is not None:
            E = update_e(S,D,X,beta,w)
        U = update_u(U,X,Y)
        if np.linalg.norm(X-Y)< tol and rho*np.linalg.norm(Y-Y_old)<tol:
            return Y,E
    return Y,E


def anomaly_scores(E, window=50):
    """Return one score per window: the norm of E across all signals."""
    E_window = E.reshape(E.shape[0], -1, window)
    return np.linalg.norm(E_window, axis=(0, 2))


def detect(scores, threshold):
    """Return True for each window whose score is above threshold."""
    return scores > threshold
