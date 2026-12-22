"""2x2 similarity model of v5 Section 5: helper functions."""
import numpy as np
from scipy.optimize import brentq

class Game:
    def __init__(s, R, L, W, P, pi, a0, tau):
        s.R, s.L, s.W, s.P, s.pi, s.a0, s.tau = R, L, W, P, pi, a0, tau
        s.c0 = pi - a0
        s.k = R + P - L - W
        s.G = a0*(R-P) + (1-a0)*(L-P)
        s.hbar = max(W-P, R-L); s.hlow = min(W-P, R-L)
        s.g0c = 4*tau - 2*s.k*s.c0          # gamma_0
    def h(s, x): return (s.W-s.P) + s.k*x
    def g0(s, x, m): return s.G + s.k*(s.c0*x + (1-s.pi)*m)
    def cstar(s, x, m, th=0.0):
        return (s.tau*np.log(x/(1-x)) - s.g0(x, m) - th)/s.h(x)
    def phi(s, x, m, th=0.0): return s.h(x)*(s.cstar(x, m, th) - s.c0)
    def dphi(s, x): return s.tau/(x*(1-x)) - 2*s.k*s.c0
    def xhat(s, m, th=0.0):
        return brentq(lambda x: s.phi(x, m, th), 1e-13, 1-1e-13, xtol=1e-15)
    def xgroup(s, w, m, th=0.0):
        """inflated group of mass w: phi(x;m)-th = (1-pi) h(x) w"""
        return brentq(lambda x: s.phi(x, m, th) - (1-s.pi)*s.h(x)*w, 1e-13, 1-1e-13, xtol=1e-15)
    def mo(s):
        return brentq(lambda m: m - s.xhat(m), 1e-9, 1-1e-9, xtol=1e-15)
    def UpsH(s):
        m = s.mo()
        return (1-s.pi)*s.h(m)/(s.dphi(m) - (1-s.pi)*s.k)
    def Kbar(s): return (1-s.pi)*s.hbar/s.g0c
    def varsigma(s):  # 1 - sup xhat'
        return 1.0 if s.k <= 0 else 1 - (1-s.pi)*s.k/s.g0c

def groups_eq(g, w, rest=0.0, th=None):
    """Population of inflated groups w_k (types th_k) + 'rest' mass spread just below xhat(m).
    Returns mean m and positions."""
    w = np.asarray(w, float); th = np.zeros_like(w) if th is None else np.asarray(th, float)
    def F(m):
        xs = [g.xgroup(wk, m, tk) for wk, tk in zip(w, th)]
        return m - (np.dot(w, xs) + rest*g.xhat(m))
    m = brentq(F, 1e-9, 1-1e-9, xtol=1e-14)
    return m, [g.xgroup(wk, m, tk) for wk, tk in zip(w, th)]
