"""Tests for addict.py. Run with: python -m pytest addict_test.py -v"""

import numpy as np
import pytest

from addict import addict_scores, correlation_weights, make_windows, solve_addict

P, SIZE = 2, 20


def make_problem():
    """Normal windows made from the dictionary, then two planted anomalies."""
    rng = np.random.default_rng(0)
    Phi = rng.normal(size=(P * SIZE, 8))
    Phi /= np.linalg.norm(Phi, axis=0)
    X = np.zeros((8, 6))
    X[rng.integers(0, 8, size=6), np.arange(6)] = 3.0
    W = Phi @ X
    W[5:10, 2] += 2.0     # window 2: bump in signal 0
    W[SIZE:, 4] = 0       # window 4: signal 1 misses its half of the atom
    return W, Phi


def test_make_windows():
    S = np.array([[1, 2, 3, 4, 5], [6, 7, 8, 9, 10]])
    np.testing.assert_array_equal(
        make_windows(S, 2, 2), [[1, 3], [2, 4], [6, 8], [7, 9]])


def test_correlation_weights():
    s = np.array([1.0, -1.0, 1.0, -1.0])
    S = np.array([s, s, s])
    R = np.array([2 * s, [1.0, 1.0, -1.0, -1.0], np.ones(4)])
    # Correlations are 1, 0 and undefined.
    np.testing.assert_allclose(
        correlation_weights(S, R, 0.5), [[4], [1 / 1.5 ** 2], [1]])


def test_addict_solution_is_optimal():
    """Check the optimality conditions of Eq. 8, whatever the algorithm."""
    W, Phi = make_problem()
    a, b = 0.1, 0.5
    Z, E = solve_addict(W, Phi, P, a, b, max_iter=20000, tol=1e-10)

    residual = W - Phi @ Z - E
    gradient = Phi.T @ residual
    assert np.all(np.abs(gradient) <= a + 1e-6)
    np.testing.assert_allclose(gradient[Z != 0], a * np.sign(Z[Z != 0]), atol=1e-6)

    for p in range(P):
        rows = slice(p * SIZE, (p + 1) * SIZE)
        for k in range(W.shape[1]):
            r, e = residual[rows, k], E[rows, k]
            if np.any(e):
                np.testing.assert_allclose(r, b * e / np.linalg.norm(e), atol=1e-6)
            else:
                assert np.linalg.norm(r) <= b + 1e-6


@pytest.mark.parametrize("alpha", [None, 0.5])
def test_anomalies_are_found(alpha):
    W, Phi = make_problem()
    _, E = solve_addict(W, Phi, P, a=0.1, b=0.5, alpha=alpha)
    np.testing.assert_array_equal(
        addict_scores(E) > 0, [False, False, True, False, True, False])


def test_waddict_uses_its_weights():
    """At the end, E must be the residual shrunk by b * w_p in each window."""
    W, Phi = make_problem()
    b, alpha = 0.5, 0.5
    Z, E = solve_addict(W, Phi, P, 0.1, b, alpha=alpha, max_iter=20000, tol=1e-10)
    R = Phi @ Z
    for p in range(P):
        rows = slice(p * SIZE, (p + 1) * SIZE)
        for k in range(W.shape[1]):
            s, r = W[rows, k], R[rows, k]
            c = np.corrcoef(s, r)[0, 1] if np.any(s) else alpha
            q = s - r
            factor = max(0, 1 - b / (1 + alpha - c) ** 2 / np.linalg.norm(q))
            np.testing.assert_allclose(E[rows, k], factor * q, atol=1e-6)
