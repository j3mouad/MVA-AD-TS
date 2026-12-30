"""Tests for solver.py. Run with: python -m pytest solver_test.py -v

Functions that are not written yet are skipped, not failed.
"""

import numpy as np
import pytest

import solver


def run(name, *args, **kwargs):
    """Call a solver function, or skip the test if it isn't written yet."""
    try:
        return getattr(solver, name)(*args, **kwargs)
    except NotImplementedError:
        pytest.skip("solver not fully written yet")


def circular_convolution(D, X):
    """Slow but obvious version of D X, without any FFT."""
    P, M, L = D.shape
    N = X.shape[-1]
    X = np.broadcast_to(X, (P, M, N))
    out = np.zeros((P, N))
    for p in range(P):
        for m in range(M):
            for k in range(L):
                out[p] += D[p, m, k] * np.roll(X[p, m], k)
    return out


def make_signals():
    """Two signals built from known filters and sparse shared activations."""
    rng = np.random.default_rng(0)
    D = rng.normal(size=(2, 2, 10))
    D /= np.linalg.norm(D, axis=-1, keepdims=True)
    Y = np.zeros((2, 200))
    Y[0, [20, 100, 160]] = 1.0
    Y[1, [60, 130]] = 1.0
    return D, Y, circular_convolution(D, Y)


# --- Helpers ---

def test_soft_threshold():
    V = np.array([[3.0, 0.5], [-2.0, 0.0]])
    np.testing.assert_allclose(run("soft_threshold", V, 1.0), [[2, 0], [-1, 0]])


@pytest.mark.parametrize("N", [16, 17])
@pytest.mark.parametrize("shared", [False, True])
def test_reconstruct(N, shared):
    rng = np.random.default_rng(0)
    D = rng.normal(size=(2, 3, 4))
    X = rng.normal(size=(3, N) if shared else (2, 3, N))
    np.testing.assert_allclose(
        run("reconstruct", D, X), circular_convolution(D, X), atol=1e-10)


# --- The four steps ---

@pytest.mark.parametrize("N", [16, 17])
def test_update_x(N):
    """Compare with np.linalg.solve on the same problem written without FFT.

    For each signal, X minimises
        1/2 ||s - e - A x||^2 + rho/2 ||x - (y - u)||^2
    where A is the matrix that convolves with the filters.
    """
    rng = np.random.default_rng(0)
    P, M, L, rho = 2, 3, 4, 0.7
    D = rng.normal(size=(P, M, L))
    S, E = rng.normal(size=(2, P, N))
    Y = rng.normal(size=(M, N))
    U = rng.normal(size=(P, M, N))

    X = run("update_x", S, E, D, Y, U, rho)

    assert X.shape == (P, M, N)
    for p in range(P):
        A = np.zeros((N, M * N))
        for m in range(M):
            for n in range(N):
                for k in range(L):
                    A[(n + k) % N, m * N + n] += D[p, m, k]
        right = A.T @ (S[p] - E[p]) + rho * (Y - U[p]).ravel()
        expected = np.linalg.solve(A.T @ A + rho * np.eye(M * N), right)
        np.testing.assert_allclose(X[p].ravel(), expected, atol=1e-10)


def test_update_y():
    X = np.array([[[4.0, 1.0, -3.0]], [[1.0, 0.0, -2.0]]])
    U = np.array([[[1.0, 0.0, 0.0]], [[0.0, 0.0, -1.0]]])
    # Mean of X + U is [3, 0.5, -3] and the threshold is lam / rho = 1.
    np.testing.assert_allclose(run("update_y", X, U, 2.0, 2.0), [[2, 0, -2]])


def test_update_e():
    # X = 0, so the residual is S. Each row holds two windows of 2 samples.
    S = np.array([[3.0, 4.0, 0.3, 0.4], [0.0, 0.0, 6.0, 8.0]])
    D, X = np.ones((2, 1, 2)), np.zeros((2, 1, 4))
    E = run("update_e", S, D, X, 1.0, 2)
    # Window norms are 5, 0.5 / 0, 10, so the factors are 0.8, 0 / 0, 0.9.
    np.testing.assert_allclose(E, [[2.4, 3.2, 0, 0], [0, 0, 5.4, 7.2]])


def test_update_u():
    U = np.ones((2, 1, 2))
    X = np.array([[[1.0, 2.0]], [[3.0, 4.0]]])
    Y = np.array([[1.0, 1.0]])
    np.testing.assert_allclose(run("update_u", U, X, Y), [[[1, 2]], [[3, 4]]])


# --- Scoring ---

def test_anomaly_scores():
    E = np.array([[3.0, 0.0, 0.0, 0.0], [0.0, 4.0, 0.0, 2.0]])
    np.testing.assert_allclose(run("anomaly_scores", E, window=2), [5, 2])


def test_detect():
    flags = run("detect", np.array([0.5, 1.0, 2.0]), 1.0)
    np.testing.assert_array_equal(flags, [False, False, True])


# --- The full solver ---

def test_solve_without_anomaly_term():
    """The version Person B needs: E stays at 0 and the signals are rebuilt."""
    D, _, S = make_signals()
    Y, E = run("solve", S, D, lam=0.001, rho=0.1)
    assert Y.shape == (2, 200)
    assert np.all(E == 0)
    error = np.linalg.norm(S - circular_convolution(D, Y))
    assert error < 0.05 * np.linalg.norm(S)


def test_solve_normal_signals_give_no_anomaly():
    D, _, S = make_signals()
    _, E = run("solve", S, D, lam=0.01, rho=0.1, beta=0.2, w=50)
    assert np.all(E == 0)


def test_solve_univariate_anomaly():
    """A bump added to signal 0 only."""
    D, _, S = make_signals()
    S[0, 110:120] += 2.0
    _, E = run("solve", S, D, lam=0.01, rho=0.1, beta=0.2, w=50)
    scores = run("anomaly_scores", E, window=50)
    assert np.argmax(scores) == 2
    assert scores[2] > 5 * np.delete(scores, 2).max()


def test_solve_multivariate_anomaly():
    """Signal 1 misses its half of a filter pair.

    Each signal looks normal alone, so only the shared version should see it.
    We keep one filter pair: with as many filters as signals, the shared
    activations are flexible enough to explain the anomaly away.
    """
    D, Y_true, _ = make_signals()
    D, Y_true = D[:, :1], Y_true[:1]
    S = circular_convolution(D, Y_true)
    Y_missing = Y_true.copy()
    Y_missing[0, 100] = 0
    S[1] = circular_convolution(D[1:], Y_missing)[0]
    settings = dict(lam=0.01, rho=0.1, beta=0.2, w=50)

    _, E = run("solve", S, D, **settings)
    scores = run("anomaly_scores", E, window=50)
    assert np.argmax(scores) == 2
    assert scores[2] > 0.1

    for p in range(2):
        _, E_alone = run("solve", S[p:p + 1], D[p:p + 1], **settings)
        assert np.all(E_alone == 0)
