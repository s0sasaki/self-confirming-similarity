"""Exact identification bound u_T for binary outputs (Theorems 4.4 and 4.6).

The partner-type law mu is passed as a discrete measure (atoms in [0, 1] with
nonnegative weights). A continuous stranger law can be passed through a
Gauss quadrature rule with enough nodes (see `beta_quadrature`), which matches
every moment up to the degrees used here exactly.

Main entry points
-----------------
christoffel(atoms, weights, S, n)   lambda_n(sigma; S)
Lambda_T(atoms, weights, S, T)      Theorem 4.6 (min of two Christoffel functions)
u_T(atoms, weights, S, T)           sharp upper end of the identified set for q
gap_T(atoms, weights, S, T)         u_T - mu({S}) = Lambda_T(mu_perp; S)
u_T_lp(atoms, weights, S, T)        same quantity from the primal LP (Theorem 4.4), for checks
"""
from __future__ import annotations

import numpy as np
from numpy.polynomial import chebyshev as _cheb

ATOM_TOL = 1e-12  # atoms closer than this to S are treated as sitting at S


def _as_measure(atoms, weights):
    x = np.asarray(atoms, dtype=float).ravel()
    w = np.asarray(weights, dtype=float).ravel()
    if x.shape != w.shape:
        raise ValueError("atoms and weights must have the same length")
    if np.any(w < 0):
        raise ValueError("weights must be nonnegative")
    if np.any((x < -1e-12) | (x > 1 + 1e-12)):
        raise ValueError("atoms must lie in [0, 1]")
    keep = w > 0
    return np.clip(x[keep], 0.0, 1.0), w[keep]


def christoffel(atoms, weights, S: float, n: int) -> float:
    """lambda_n(sigma; S) = inf { int r^2 dsigma : deg r <= n, r(S) = 1 }.

    Solved as an equality-constrained least-squares problem in the Chebyshev
    basis on [0, 1]; returns 0 (up to rounding) when sigma is carried by at most
    n points other than S, and +inf for n < 0.
    """
    if n < 0:
        return float("inf")
    x, w = _as_measure(atoms, weights)
    if x.size == 0:
        return 0.0
    V = _cheb.chebvander(2.0 * x - 1.0, n)               # (atoms, n+1)
    c = _cheb.chebvander(np.array([2.0 * S - 1.0]), n)[0]  # value of basis at S
    M = np.sqrt(w)[:, None] * V
    # r = r0 + Z y with c.r0 = 1 and Z an orthonormal basis of c-perp
    r0 = c / (c @ c)
    if n == 0:
        res = M @ r0
        return float(res @ res)
    Q, _ = np.linalg.qr(np.column_stack([c, np.eye(n + 1)]))
    Z = Q[:, 1 : n + 1]
    y, *_ = np.linalg.lstsq(M @ Z, -(M @ r0), rcond=None)
    res = M @ (r0 + Z @ y)
    return float(max(res @ res, 0.0))


def Lambda_T(atoms, weights, S: float, T: int) -> float:
    """Theorem 4.6: Lambda_T(sigma; S) for binary outputs, S in (0, 1)."""
    if not 0.0 < S < 1.0:
        raise ValueError("S must lie strictly inside (0, 1)")
    if T < 1:
        raise ValueError("T must be >= 1")
    x, w = _as_measure(atoms, weights)
    m = T // 2
    if T % 2 == 0:
        a = christoffel(x, w, S, m)
        b = christoffel(x, w * x * (1 - x), S, m - 1) / (S * (1 - S))
    else:
        a = christoffel(x, w * x, S, m) / S
        b = christoffel(x, w * (1 - x), S, m) / (1 - S)
    return min(a, b)


def mass_at(atoms, weights, S: float, tol: float = ATOM_TOL) -> float:
    x, w = _as_measure(atoms, weights)
    return float(w[np.abs(x - S) <= tol].sum())


def gap_T(atoms, weights, S: float, T: int, tol: float = ATOM_TOL) -> float:
    """Identification gap Lambda_T(mu_perp; S) = u_T - mu({S})."""
    x, w = _as_measure(atoms, weights)
    away = np.abs(x - S) > tol
    if not away.any():
        return 0.0
    return Lambda_T(x[away], w[away], S, T)


def u_T(atoms, weights, S: float, T: int, tol: float = ATOM_TOL) -> float:
    """Sharp upper end of the identified interval [0, u_T] for the copy share."""
    return mass_at(atoms, weights, S, tol) + gap_T(atoms, weights, S, T, tol)


def u_T_lp(atoms, weights, S: float, T: int, grid_size: int = 4001) -> float:
    """Primal of Theorem 4.4 on a grid: maximise mass at S subject to matching the
    law of T-round counts. Used only to cross-check the closed form."""
    from math import comb

    from scipy.optimize import linprog

    x, w = _as_measure(atoms, weights)
    grid = np.linspace(0.0, 1.0, grid_size)
    grid = grid[np.abs(grid - S) > 1e-9]
    k = np.arange(T + 1)
    binom = np.array([comb(T, int(j)) for j in k], dtype=float)

    def count_law(pts):
        pts = np.asarray(pts, float)[None, :]
        return binom[:, None] * pts ** k[:, None] * (1 - pts) ** (T - k[:, None])

    target = count_law(x) @ w
    B_grid = count_law(grid)
    b_S = count_law([S])[:, 0]
    A_eq = np.column_stack([b_S, B_grid])
    scale = 1.0 / np.maximum(np.abs(A_eq).max(axis=1), 1e-300)  # row scaling
    cost = np.zeros(A_eq.shape[1])
    cost[0] = -1.0
    res = linprog(cost, A_eq=A_eq * scale[:, None], b_eq=target * scale,
                  bounds=(0, None), method="highs")
    if not res.success:
        raise RuntimeError(res.message)
    return float(res.x[0])


def beta_quadrature(a: float, b: float, n_nodes: int = 200):
    """Gauss-Jacobi nodes/weights for Beta(a, b) on [0, 1] (weights sum to 1).
    Exact for polynomials of degree < 2 * n_nodes."""
    from scipy.special import roots_jacobi

    t, wt = roots_jacobi(n_nodes, b - 1.0, a - 1.0)  # (1-t)^(b-1) (1+t)^(a-1)
    x = (t + 1.0) / 2.0
    return x, wt / wt.sum()
