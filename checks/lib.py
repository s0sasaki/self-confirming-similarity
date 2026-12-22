"""Shared helpers: Christoffel functions, the moment-problem LPs, discretised measures."""
import numpy as np
from numpy.polynomial import chebyshev as C
from scipy.optimize import linprog


def basis(x, T):
    """Chebyshev basis T_k(2x-1), k=0..T, evaluated at points x (shape n x (T+1))."""
    x = np.atleast_1d(np.asarray(x, float))
    return C.chebvander(2 * x - 1, T)


def christoffel(pts, wts, S, n, weight=None):
    """lambda_n(h sigma; S) for discrete sigma = sum wts*delta_pts and weight h (callable or None)."""
    if n < 0:
        return np.inf
    h = np.ones_like(pts) if weight is None else weight(pts)
    V = basis(pts, n)
    G = V.T @ (V * (h * wts)[:, None])
    v = basis(S, n)[0]
    try:
        sol = np.linalg.solve(G, v)
    except np.linalg.LinAlgError:
        return 0.0
    val = v @ sol
    return 0.0 if val <= 0 else 1.0 / val


def Lambda_formula(pts, wts, S, T):
    """Theorem 4.6 (S interior) and the endpoint version (S = 0 or 1)."""
    m = T // 2
    w = lambda x: x * (1 - x)
    if S == 1.0:
        return christoffel(pts, wts, 1.0, m) if T % 2 == 0 else christoffel(pts, wts, 1.0, m, lambda x: x)
    if S == 0.0:
        return christoffel(pts, wts, 0.0, m) if T % 2 == 0 else christoffel(pts, wts, 0.0, m, lambda x: 1 - x)
    if T % 2 == 0:
        return min(christoffel(pts, wts, S, m), christoffel(pts, wts, S, m - 1, w) / w(S))
    return min(christoffel(pts, wts, S, m, lambda x: x) / S,
               christoffel(pts, wts, S, m, lambda x: 1 - x) / (1 - S))


def Lambda_LP(pts, wts, S, T, grid=np.linspace(0, 1, 4001), W=None):
    """inf { int p dsigma : p in P_T, p >= 0 on grid, p(S) = 1 }   (W=None)
       inf { int p dsigma : p in P_T, p >= 0 on grid, p >= 1 on grid cap W }   (W=(lo,hi))."""
    c = wts @ basis(pts, T)
    G = basis(grid, T)
    A_ub, b_ub = [-G], [np.zeros(len(grid))]
    A_eq = b_eq = None
    if W is None:
        A_eq, b_eq = basis(S, T), [1.0]
    else:
        inW = grid[(grid >= W[0]) & (grid <= W[1])]
        A_ub.append(-basis(inW, T)); b_ub.append(-np.ones(len(inW)))
    res = linprog(c, A_ub=np.vstack(A_ub), b_ub=np.concatenate(b_ub), A_eq=A_eq, b_eq=b_eq,
                  bounds=[(None, None)] * (T + 1), method="highs")
    assert res.status == 0, res.message
    return res.fun


def beta_measure(a, b, mass=1.0, n=2001):
    from scipy.stats import beta
    pts = (np.arange(n) + 0.5) / n
    w = beta.pdf(pts, a, b); w = mass * w / w.sum()
    return pts, w
