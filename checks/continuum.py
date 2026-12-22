"""Non-atomic SCSE_T for every T: uniform population on [x0-eps, x0+eps] where c*(x0;x0) = cbar in (0, c0)."""
import numpy as np
from scipy.optimize import brentq
from lib import Lambda_formula
R, L, W, P = 3.0, 0.0, 5.0, 1.0; kap = R + P - L - W
pi, rho0, tau = 0.3, 0.0, 0.25; a0, c0 = pi * rho0, pi * (1 - rho0)
h = lambda x: (W - P) + kap * x
G = a0 * (R - P) + (1 - a0) * (L - P)
cstar = lambda x, m: (tau * np.log(x / (1 - x)) - G - kap * (c0 * x + (1 - pi) * m)) / h(x)
for cbar in (0.05, 0.15, 0.25):
    x0 = brentq(lambda x: cstar(x, x) - cbar, 1e-6, 1 - 1e-6)
    # largest eps with c*(x;m) in [0,c0] for all |x-x0|,|m-x0| <= eps
    def ok(eps):
        g = np.linspace(x0 - eps, x0 + eps, 201)
        C = cstar(g[:, None], g[None, :]); return C.min() >= 0 and C.max() <= c0
    eps = max(e for e in np.linspace(1e-4, 0.3, 3000) if x0 - e > 0 and x0 + e < 1 and ok(e))
    # verify with an explicit uniform population and the T-round bound
    pts = np.linspace(x0 - eps, x0 + eps, 801); wts = np.ones_like(pts) / len(pts); m = pts @ wts
    worst = []
    for T in (1, 2, 8, 32):
        cb = np.array([c0 + (1 - pi) * Lambda_formula(pts, wts, x, T) for x in pts[::40]])
        cs = cstar(pts[::40], m); worst.append((cs.min() >= 0) and np.all(cs <= cb))
    print('cbar=%.2f: x0=%.3f, eps=%.3f, c* range on support [%.3f, %.3f], sustainable for T=1,2,8,32: %s'
          % (cbar, x0, eps, cstar(pts, m).min(), cstar(pts, m).max(), worst))
