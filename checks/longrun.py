"""Checks for Section 4.7 (equilibria under long rematching), game of Example 2.

Computes the benchmarks check-m and m-circ, checks the concentration bound of
Theorem (longrun)(iv) on the two-group equilibrium of Example 2, and runs the
sharpness construction of part (v) for several group-weight vectors.
Run: python3 checks/longrun.py
"""
import numpy as np
from scipy.optimize import brentq

R, L, W, P = 3, 0, 5, 1
pi, a0, tau = 0.3, 0.0, 0.25
c0 = pi - a0                       # rho_0 = 0
kap = R + P - L - W
G = a0 * (R - P) + (1 - a0) * (L - P)
EPS = 1e-12


def h(x): return (W - P) + kap * x
def logit(x): return np.log(x / (1 - x))
def g0(x, m): return G + kap * (c0 * x + (1 - pi) * m)
def cstar(x, m): return (tau * logit(x) - g0(x, m)) / h(x)
def phi(x, m): return tau * logit(x) - g0(x, m) - c0 * h(x)
def psi(x, m): return tau * logit(x) - g0(x, m)
def xhat(m): return brentq(lambda x: phi(x, m), EPS, 1 - EPS)
def xchk(m): return brentq(lambda x: psi(x, m), EPS, 1 - EPS)


assert kap <= 0
m_circ = brentq(lambda m: m - xhat(m), 0, 1)
m_chk = brentq(lambda m: m - xchk(m), 0, 1)
gamma0 = 4 * tau - 2 * kap * c0
hbar, hlo = max(W - P, R - L), min(W - P, R - L)
Kbar = (1 - pi) * hbar / gamma0
print(f"kappa={kap}  check-m={m_chk:.4f}  m_circ={m_circ:.4f}  Kbar={Kbar:.3f}")

# two-group equilibrium of Example 2
w, xs = [0.5, 0.5], [0.865, 0.010]
m = sum(a * b for a, b in zip(w, xs))
cs = [cstar(x, m) for x in xs]
assert all(0 <= c <= c0 + (1 - pi) * wk for c, wk in zip(cs, w))
H = sum(a * a for a in w)
print(f"Example 2: mean={m:.4f}  c*={cs[0]:.3f},{cs[1]:.3f}  excess={m - m_circ:.3f}"
      f"  bound Kbar*H={Kbar * H:.3f}")
assert m - m_circ <= Kbar * H


def build(w):
    """Sharpness construction: every group binds (1-pi)h(x_k)w_k = phi(x_k; m)."""
    def xs_of(m):
        return [brentq(lambda x: phi(x, m) - (1 - pi) * h(x) * wk, EPS, 1 - EPS) for wk in w]
    m = brentq(lambda m: m - sum(a * b for a, b in zip(w, xs_of(m))), 0, 1)
    return m, xs_of(m)


for w in [[1.0], [.6, .4], [.5, .3, .2], [.4, .3, .2, .1], [.1] * 10]:
    w = np.array(w) + 1e-6 * np.arange(len(w))
    w = w / w.sum()                                  # distinct weights
    m, xs = build(w)
    H = float((w ** 2).sum())
    ok = all(0 <= cstar(x, m) <= c0 + (1 - pi) * wk + 1e-9 for x, wk in zip(xs, w))
    assert ok and len(set(np.round(xs, 12))) == len(xs)
    assert m - m_circ <= Kbar * H
    print(f"n={len(w):2d}  H={H:.3f}  mean={m:.4f}  excess={m - m_circ:.4f}"
          f"  excess/H={(m - m_circ) / H:.3f}")

# v5: sharp constant of Theorem (longrun)(vi) for many small groups
dphi = lambda z: tau / (z * (1 - z)) - 2 * kap * c0
UpsH = (1 - pi) * h(m_circ) / (dphi(m_circ) + (1 - pi) * abs(kap))
print(f"Upsilon_H={UpsH:.4f}")
for n in [10, 20, 50, 100, 200]:
    w = np.ones(n) + 1e-4 * np.arange(n); w = w / w.sum()
    m, xs = build(w); H = float((w ** 2).sum())
    print(f"n={n:3d}  H={H:.4f}  (mean-m_circ)/H={(m - m_circ) / H:.4f}")
