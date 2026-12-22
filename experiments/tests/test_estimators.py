import numpy as np
from scipy.stats import binom

from simid.christoffel import beta_quadrature
from simid.estimators import FixedNeedle, SplitRound, Window, dictionary_ucb, needle_G, u_statistics

S = 0.6


def test_needle_bias_matches_appendix_c():
    x, w = beta_quadrature(2, 3, 200)
    bias = [round(float(0.7 * FixedNeedle(S, T).expected(x) @ w), 3) for T in range(4, 29, 4)]
    assert bias == [0.398, 0.263, 0.185, 0.137, 0.107, 0.089, 0.078]
    assert abs(100 * float(0.7 * FixedNeedle(S, 100).expected(x) @ w) - 2.44) < 0.01


def test_bernstein_unbiased():
    for T in (3, 6, 9):
        nd = FixedNeedle(S, T)
        for Q in (0.1, 0.45, 0.6, 0.9):
            assert abs(binom.pmf(np.arange(T + 1), T, Q) @ nd.b - nd.poly(Q)[0]) < 1e-9
        assert abs(nd.poly(S)[0] - 1) < 1e-12


def test_needle_G_properties():
    for tau in range(1, 9):
        G = needle_G(tau)
        u = np.linspace(-2, 2, 401)
        vals = np.polynomial.polynomial.polyval(u, G)
        assert abs(G[0] - 1) < 1e-12 and len(G) <= tau + 1
        assert np.all(vals >= -1e-12)          # sum of shifted Fejer kernels
        assert vals.max() <= 1 + 1e-12


def test_u_statistics_unbiased():
    N = 7
    U = u_statistics(np.arange(N + 1), N, S, 5)
    for Q in (0.2, 0.55, 0.8):
        EU = binom.pmf(np.arange(N + 1), N, Q) @ U
        assert np.allclose(EU, [(Q - S) ** l for l in range(6)], atol=1e-12)


def test_split_round_copies_unbiased():
    for tau in (1, 2, 3):
        sr = SplitRound(S, 12, tau)
        assert abs(sr.expected(S)[0] - 1) < 1e-12


def test_ucb_coverage_monte_carlo():
    rng = np.random.default_rng(1)
    nd = FixedNeedle(S, 6)
    cover = 0
    for _ in range(400):
        Q = np.where(rng.random(300) < 0.3, S, rng.beta(2, 3, 300))
        X = rng.binomial(6, Q)
        cover += nd.ucb(X, 0.1) >= 0.3
        assert dictionary_ucb(X, S, 6, 0.1)[0] >= 0  # runs
    assert cover / 400 >= 0.9


def test_window_expected():
    w = Window(S, 10, 1000)
    Q = 0.3
    X = np.random.default_rng(0).binomial(10, Q, 200000)
    assert abs(w.values(X).mean() - w.expected(Q)[0]) < 0.005
