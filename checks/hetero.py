"""v5: benchmark of Proposition (hetero) for the game of Example 2 with types uniform on
[-s, s]: the correct-belief mean m_F and the spread of correct-belief behaviour.
Run: python3 checks/hetero.py"""
import numpy as np
from scipy.optimize import brentq
R, L, W, P = 3, 0, 5, 1; pi, a0, tau = 0.3, 0.0, 0.25; c0 = pi - a0
kap = R + P - L - W; G = a0 * (R - P) + (1 - a0) * (L - P)
h = lambda x: (W - P) + kap * x
logit = lambda x: np.log(x / (1 - x))
g0 = lambda x, m: G + kap * (c0 * x + (1 - pi) * m)
phi = lambda x, m, t: tau * logit(x) - g0(x, m) - c0 * h(x) - t
xh = lambda m, t: brentq(lambda x: phi(x, m, t), 1e-12, 1 - 1e-12)
for s in [0, 0.25, 0.5, 1.0]:
    th = np.linspace(-s, s, 201) if s > 0 else np.array([0.0])
    mF = brentq(lambda m: m - np.mean([xh(m, t) for t in th]), 0, 1)
    xs = [xh(mF, t) for t in th]
    print(f"s={s:.2f}  m_F={mF:.4f}  behaviour in [{min(xs):.3f},{max(xs):.3f}]")
