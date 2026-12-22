"""Theorem 4.6 against the LP of Theorem 4.4 and the numbers in Appendix C."""
import numpy as np
import pytest

from simid.christoffel import beta_quadrature, gap_T, u_T, u_T_lp

S = 0.6


def test_finite_support_example():
    atoms, w = [S, 0.2, 0.5, 0.85], [0.3] + [0.7 / 3] * 3
    got = [round(u_T(atoms, w, S, T), 4) for T in range(1, 8)]
    assert got == [0.9028, 0.8226, 0.6929, 0.5445, 0.5012, 0.3, 0.3]  # Corollary 4.7: exact from T = 6


def test_clone_example():
    atoms, w = [S, S, 0.2, 0.85], [0.3, 0.175, 0.2625, 0.2625]
    assert [round(u_T(atoms, w, S, T), 3) for T in (1, 2, 3, 4, 5)] == [0.934, 0.789, 0.717, 0.475, 0.475]


@pytest.mark.parametrize("T", range(1, 11))
def test_formula_equals_lp(T):
    rng = np.random.default_rng(T)
    atoms = np.r_[S, rng.uniform(0, 1, 15)]
    w = np.r_[0.3, rng.dirichlet(np.ones(15)) * 0.7]
    assert abs(u_T(atoms, w, S, T) - u_T_lp(atoms, w, S, T)) < 2e-4  # LP is on a grid


def test_beta_example_appendix_c():
    x, wq = beta_quadrature(2, 3, 200)
    A = np.r_[x, 0.2, 1.0, S]
    W = np.r_[0.5 * wq, 0.1, 0.05, 0.35]
    assert abs(u_T(A, W, S, 3) - 0.581675) < 1e-6
    assert abs(u_T(A, W, S, 12) - 0.459296) < 1e-6


def test_uniform_sharp_asymptotics_table():
    x, w = np.polynomial.legendre.leggauss(400)
    x, w = (x + 1) / 2, 0.7 * w / 2
    got = [round(T * gap_T(x, w, S, T), 3) for T in (8, 32, 80)]
    assert got == [1.680, 1.977, 2.085]
