#!/usr/bin/env python3
"""T-round overlap and T-round concentration of a population of binary-output types.

Implements, for a discrete population law Xi = sum_i v_i delta_{x_i} on [0, 1]:
  ell_T(Xi, x) = Xi({x}) + Lambda_T(Xi - Xi({x}) delta_x ; x)      (Lemma 15(iii))
  H_T(Xi)      = sum_i v_i ell_T(Xi, x_i)                         (Definition 6(ii))
with Lambda_T computed by the Christoffel formula of Theorem 12.

Usage:
  python concentration.py pool.csv [--T 1 2 4 8 16 32] [--at S]
pool.csv has a column `type` (estimated probability of output 1) and optionally
`group` (configuration id: rows with the same group are merged into one atom at
their mean type) and `weight` (default: equal weights).

Plug-in caveat: types estimated from few calls spread exact atoms into nearby
points, which lowers ell_T and so understates concentration. Group rows that share
a configuration (same model, prompt and sampling settings) with `group`.
"""
import argparse, csv, sys
import numpy as np
from numpy.polynomial import legendre as L

def _basis(y, n):
    """Shifted Legendre basis P_k(2y-1), k = 0..n, evaluated at points y (rows)."""
    return L.legvander(2*np.asarray(y, float) - 1, n)

def christoffel(points, weights, S, n):
    """lambda_n(rho; S) = inf { int r^2 d rho : deg r <= n, r(S) = 1 } for discrete rho."""
    if n < 0:
        return np.inf
    pts = np.asarray(points, float); w = np.asarray(weights, float)
    keep = w > 0
    pts, w = pts[keep], w[keep]
    if len(pts) <= n:           # r can vanish at every atom (S is not an atom of rho)
        return 0.0
    A = np.sqrt(w)[:, None] * _basis(pts, n)
    e = _basis([S], n)[0]
    # minimise |A c|^2 subject to e.c = 1  ->  1 / (e^T (A^T A)^+ e)
    U, s, Vt = np.linalg.svd(A, full_matrices=False)
    tol = s.max() * 1e-13 * max(A.shape)
    if (s < tol).any():
        # e outside the row space of A means value 0; inside, use the pseudo-inverse
        r = int((s >= tol).sum())
        Vr = Vt[:r]
        if np.linalg.norm(e - Vr.T @ (Vr @ e)) > 1e-9 * np.linalg.norm(e):
            return 0.0
        z = (Vr @ e) / s[:r]
    else:
        z = (Vt @ e) / s
    return 1.0 / float(z @ z)

def Lambda_T(points, weights, S, T):
    """Theorem 12: identification gap Lambda_T(sigma; S) for discrete sigma, S in (0,1)."""
    p = np.asarray(points, float); w = np.asarray(weights, float)
    m = T // 2
    if T % 2 == 0:
        a = christoffel(p, w, S, m)
        b = christoffel(p, w * p * (1 - p), S, m - 1) / (S * (1 - S))
    else:
        a = christoffel(p, w * p, S, m) / S
        b = christoffel(p, w * (1 - p), S, m) / (1 - S)
    return min(a, b)

def ell_T(points, weights, x, T, tol=1e-12):
    p = np.asarray(points, float); w = np.asarray(weights, float)
    at = np.abs(p - x) <= tol
    return float(w[at].sum()) + Lambda_T(p[~at], w[~at], x, T)

def H_T(points, weights, T):
    p = np.asarray(points, float); w = np.asarray(weights, float); w = w / w.sum()
    return float(sum(wi * ell_T(p, w, xi, T) for xi, wi in zip(p, w)))

def H_inf(points, weights):
    w = np.asarray(weights, float); w = w / w.sum()
    return float((w**2).sum())       # points are distinct atoms after grouping

def load(path):
    rows = list(csv.DictReader(open(path)))
    groups = {}
    for i, r in enumerate(rows):
        g = r.get('group') or f'row{i}'
        wt = float(r['weight']) if r.get('weight') else 1.0
        groups.setdefault(g, []).append((float(r['type']), wt))
    pts = np.array([np.average([t for t, _ in v], weights=[u for _, u in v]) for v in groups.values()])
    wts = np.array([sum(u for _, u in v) for v in groups.values()])
    return pts, wts / wts.sum()

if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('pool'); ap.add_argument('--T', type=int, nargs='+', default=[1, 2, 4, 8, 16, 32])
    ap.add_argument('--at', type=float, default=None,
                    help="also print ell_T(Xi, S) at the agent's own type S (S need not be in the pool)")
    a = ap.parse_args()
    pts, wts = load(a.pool)
    if ((pts <= 0) | (pts >= 1)).any():
        sys.exit('types must lie strictly inside (0, 1) to be evaluated as own behaviour')
    print(f'{len(pts)} atoms; Herfindahl index H_inf = {H_inf(pts, wts):.4f}')
    for T in a.T:
        line = f'T = {T:3d}   H_T = {H_T(pts, wts, T):.4f}'
        if a.at is not None:
            line += f'   ell_T(Xi, S={a.at:.3f}) = {ell_T(pts, wts, a.at, T):.4f}'
        print(line)
