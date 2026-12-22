"""Remark (small noise), game of Example 2 with kappa < 0.
For tau -> 0: m_o(tau) -> m_o^0 at rate sqrt(tau log2 / (|kappa| c0)), Kbar(tau) <= Kbar_0 = (1-pi) hbar / (2|kappa| c0),
and the largest excess / H_inf over the sharpness constructions stays below Kbar_0.
Run: python3 checks/smallnoise.py"""
import sys, os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from v6lib import Game as _Game, groups_eq
from scipy.optimize import brentq
from scipy.special import expit

class Game(_Game):
    """same model; roots found in logit space so that tiny tau does not leave the bracket"""
    def _root(s, f):
        z = brentq(f, -80/s.tau, 80/s.tau, xtol=1e-12); return expit(z)
    def _F(s, z, m, th, w):
        x = expit(z); return s.tau*z - s.g0(x, m) - th - s.c0*s.h(x) - (1-s.pi)*s.h(x)*w
    def xhat(s, m, th=0.0): return s._root(lambda z: s._F(z, m, th, 0.0))
    def xgroup(s, w, m, th=0.0): return s._root(lambda z: s._F(z, m, th, w))

R, L, W, P, pi, a0 = 3, 0, 5, 1, 0.3, 0.0
c0, k = pi - a0, R + P - L - W
# noiseless benchmark: g0(x;m) + c0 h(x) = 0 at m = x (interior here)
g = Game(R, L, W, P, pi, a0, 1.0)
mo0 = (g.G + c0*(W-P)) / -(k*c0 + k*(1-pi) + c0*k)   # linear in x when m = x
Kb0 = (1-pi)*max(W-P, R-L) / (2*abs(k)*c0)
Ups0 = (1-pi)*g.h(mo0) / (2*abs(k)*c0 + (1-pi)*abs(k))
print(f"m_o^0 = {mo0:.4f}  Kbar_0 = {Kb0:.3f}  Upsilon_H(0) = {Ups0:.3f}")
for tau in [0.25, 0.01, 1e-4]:
    g = Game(R, L, W, P, pi, a0, tau); mo = g.mo()
    best = 0.0
    for n in [1, 2, 3, 5, 10, 20, 50, 100]:
        w = np.ones(n) + 1e-4*np.arange(n); w /= w.sum()
        try: m, _ = groups_eq(g, w)
        except ValueError: m = 1.0          # monoculture at full cooperation (root at the boundary)
        best = max(best, (m - mo)/(w**2).sum())
    for H in [0.01, 0.05, 0.1]:          # one group of mass sqrt(H) plus deflated mass
        w1 = np.sqrt(H); m, _ = groups_eq(g, [w1], rest=1-w1); best = max(best, (m - mo)/H)
    rate = np.sqrt(tau*np.log(2)/(abs(k)*c0))
    print(f"tau={tau:<7g} m_o={mo:.4f}  |m_o-m_o^0|={abs(mo-mo0):.4f} <= {rate:.4f}  "
          f"Kbar={g.Kbar():.3f}  UpsH={g.UpsH():.3f}  max excess/H={best:.3f}")
