"""Finite-sample estimators of the copy share (Section 5), binary outputs.

Data for partner i: counts X_i ~ Bin(T, Q_i). The split-round estimator also
needs the counts on the two halves of the rounds, X'_i and X''_i.

Every estimator exposes
    estimate(...)   the value computed from data
    expected(Q)     E[contribution | partner type Q]; averaging it over the true
                    partner types gives the estimator's exact mean, so bias can be
                    separated from sampling noise when the types are known.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from fractions import Fraction
from math import comb, log, sqrt

import numpy as np
from scipy.stats import binom

# ----------------------------------------------------------------------------
# exact polynomial helpers (power basis, Fraction coefficients)
# ----------------------------------------------------------------------------

def _shifted_legendre(k: int) -> list[Fraction]:
    """Power coefficients of P_k(2x - 1)."""
    return [Fraction((-1) ** (k + j) * comb(k, j) * comb(k + j, j)) for j in range(k + 1)]


def _peval(coeffs, x):
    acc = 0 * x if not isinstance(x, Fraction) else Fraction(0)
    for c in reversed(coeffs):
        acc = acc * x + c
    return acc


def _pmul(a, b):
    out = [Fraction(0)] * (len(a) + len(b) - 1)
    for i, ai in enumerate(a):
        for j, bj in enumerate(b):
            out[i + j] += ai * bj
    return out


def bernstein_coeffs(coeffs, T: int) -> np.ndarray:
    """Coefficients b_k with p(x) = sum_k b_k C(T,k) x^k (1-x)^(T-k).
    E[b_X | Q] = p(Q) for X ~ Bin(T, Q)."""
    d = len(coeffs) - 1
    if d > T:
        raise ValueError("polynomial degree exceeds T")
    out = []
    for k in range(T + 1):
        s = Fraction(0)
        for j in range(min(k, d) + 1):
            s += Fraction(comb(k, j), comb(T, j)) * coeffs[j]
        out.append(s)
    return np.array([float(v) for v in out])


def needle_coeffs(S: float, m: int) -> list[Fraction]:
    """p = A^2, A = K_m(S, .)/K_m(S, S): Christoffel polynomial of Lebesgue
    measure on [0, 1] (Theorem 5.4). Degree 2m, p(S) = 1, p >= 0."""
    Sf = Fraction(S)
    A = [Fraction(0)] * (m + 1)
    K = Fraction(0)
    for k in range(m + 1):
        Pk = _shifted_legendre(k)
        pS = _peval(Pk, Sf)
        K += (2 * k + 1) * pS * pS
        for j, c in enumerate(Pk):
            A[j] += (2 * k + 1) * pS * c
    A = [a / K for a in A]
    return _pmul(A, A)


# ----------------------------------------------------------------------------
# fixed needle + Proposition 5.2 confidence bound
# ----------------------------------------------------------------------------

@dataclass
class FixedNeedle:
    """q_hat = mean_i b_{X_i}(p_T), p_T = A^2 of degree 2*floor(T/2) (Thm 5.4).
    `m` can be set to use a lower-degree needle elevated to degree T."""
    S: float
    T: int
    m: int | None = None
    coeffs: list = field(init=False, repr=False)
    b: np.ndarray = field(init=False, repr=False)

    def __post_init__(self):
        if self.m is None:
            self.m = self.T // 2
        if not 0 <= 2 * self.m <= self.T:
            raise ValueError("need 0 <= 2m <= T")
        self.coeffs = needle_coeffs(self.S, self.m)
        self.b = bernstein_coeffs(self.coeffs, self.T)

    @property
    def beta(self) -> float:
        return float(self.b.max() - self.b.min())

    def values(self, X):
        return self.b[np.asarray(X, dtype=int)]

    def estimate(self, X) -> float:
        return float(self.values(X).mean())

    def ucb(self, X, alpha: float = 0.05) -> float:
        """Proposition 5.2: P(q <= ucb) >= 1 - alpha."""
        n = len(X)
        return self.estimate(X) + self.beta * sqrt(log(1 / alpha) / (2 * n))

    def poly(self, Q):
        # p = A^2 with A evaluated through Legendre polynomials (stable for any T;
        # the power and Bernstein bases lose all digits for large T)
        from scipy.special import eval_legendre
        Q = np.atleast_1d(np.asarray(Q, dtype=float))
        ks = np.arange(self.m + 1)
        wk = (2 * ks + 1) * eval_legendre(ks, 2 * self.S - 1)
        A = (eval_legendre(ks[None, :], 2 * Q[:, None] - 1) @ wk) / (wk @ eval_legendre(ks, 2 * self.S - 1))
        return A ** 2

    def expected(self, Q):
        return self.poly(Q)


def dictionary_ucb(X, S: float, T: int, alpha: float = 0.05, ms=None):
    """min over a pre-registered dictionary of needles (degrees 2m, m in ms) of
    the Proposition 5.2 bound at level alpha/|D|. Returns (bound, best m)."""
    ms = list(ms) if ms is not None else list(range(1, T // 2 + 1))
    if not ms:
        ms = [0]
    best = (float("inf"), None)
    for m in ms:
        b = FixedNeedle(S, T, m).ucb(X, alpha / len(ms))
        if b < best[0]:
            best = (b, m)
    return best


# ----------------------------------------------------------------------------
# window estimator (Proposition 5.5)
# ----------------------------------------------------------------------------

@dataclass
class Window:
    S: float
    T: int
    n: int
    h: float | None = None  # default sqrt(log n / (2T))

    def __post_init__(self):
        if self.h is None:
            self.h = sqrt(log(max(self.n, 2)) / (2 * self.T))
        ks = np.arange(self.T + 1)
        self.inside = np.abs(ks / self.T - self.S) <= self.h + 1e-12

    def values(self, X):
        return self.inside[np.asarray(X, dtype=int)].astype(float)

    def estimate(self, X) -> float:
        return float(self.values(X).mean())

    def expected(self, Q):
        Q = np.atleast_1d(np.asarray(Q, dtype=float))
        ks = np.arange(self.T + 1)[self.inside]
        return binom.pmf(ks[None, :], self.T, Q[:, None]).sum(axis=1)


# ----------------------------------------------------------------------------
# split-round estimator (Section 5.1)
# ----------------------------------------------------------------------------

def needle_G(tau: int, D: float = 2.0) -> np.ndarray:
    """Power coefficients of the Lemma A.2 needle with j = 2 (so i = 1) on [-D, D]:
    degree <= tau, G(0) = 1, |G(u)| <= C (1 + tau|u|)^(-2).

    With k = tau + 1, J_k(phi) = (sin(k phi/2)/sin(phi/2))^2 = k + 2 sum_{l<k} (k-l) cos(l phi),
    and g(theta) = J_k(theta - pi/2) + J_k(theta + pi/2) = 2k + 4 sum_{l even} (k-l) cos(l theta)
    is a Chebyshev series in u/D = cos(theta)."""
    k = tau + 1
    cheb = np.zeros(k)
    cheb[0] = 2 * k
    for l in range(2, k, 2):
        cheb[l] = 4 * (k - l) * np.cos(l * np.pi / 2)
    g0 = 2 * k + sum(4 * (k - l) for l in range(2, k, 2))  # g(pi/2)
    cheb /= g0
    pw = np.polynomial.chebyshev.cheb2poly(cheb)          # coefficients in u/D
    return pw / D ** np.arange(len(pw))                    # coefficients in u


def _falling(x, k):
    out = np.ones_like(np.asarray(x, dtype=float))
    for i in range(k):
        out = out * (x - i)
    return out


def u_statistics(X2, N: int, S: float, L: int) -> np.ndarray:
    """Unbiased U-statistics for (Q - S)^l, l = 0..L, from X2 successes in N
    Bernoulli(Q) rounds. Returns array (len(X2), L+1)."""
    X2 = np.asarray(X2, dtype=float)
    out = np.zeros((X2.size, L + 1))
    for l in range(L + 1):
        if l > N:
            raise ValueError("local degree tau must not exceed N = T/2")
        acc = np.zeros(X2.size)
        for a in range(l + 1):
            acc += comb(l, a) * _falling(X2, a) * _falling(N - X2, l - a) \
                * (1 - S) ** a * (-S) ** (l - a)
        out[:, l] = acc / _falling(np.array(float(N)), l)
    return out


def default_tau(n: int, T: int) -> int:
    """Theorem 5.7: tau = max{1, floor(log(n/T)/5.55)}."""
    return max(1, int(np.floor(log(max(n / T, 1.0)) / 5.55)))


@dataclass
class SplitRound:
    S: float
    T: int
    tau: int = 1

    def __post_init__(self):
        if self.T % 2:
            raise ValueError("split-round estimator needs even T")
        self.N = self.T // 2
        if self.tau > self.N:
            raise ValueError("tau must be <= T/2")
        self.H = sqrt(self.tau / self.T)
        G = needle_G(self.tau)
        self.G = G
        self.a = G / self.H ** np.arange(len(G))  # coefficients of (Q - S)^l
        ks = np.arange(self.N + 1)
        self.inside = np.abs(ks / self.N - self.S) <= self.H + 1e-12
        self.W_S = float(binom.pmf(ks[self.inside], self.N, self.S).sum())

    def values(self, X1, X2):
        loc = self.inside[np.asarray(X1, dtype=int)]
        U = u_statistics(X2, self.N, self.S, len(self.a) - 1)
        return loc * (U @ self.a) / self.W_S

    def estimate(self, X1, X2) -> float:
        return float(self.values(X1, X2).mean())

    def g(self, Q):
        Q = np.asarray(Q, dtype=float)
        return np.polynomial.polynomial.polyval(Q - self.S, self.a)

    def W(self, Q):
        Q = np.atleast_1d(np.asarray(Q, dtype=float))
        ks = np.arange(self.N + 1)[self.inside]
        return binom.pmf(ks[None, :], self.N, Q[:, None]).sum(axis=1)

    def expected(self, Q):
        return self.W(Q) * self.g(Q) / self.W_S
