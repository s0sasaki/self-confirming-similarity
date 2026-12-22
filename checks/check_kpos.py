import sys; import os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from v6lib import Game, groups_eq
g = Game(R=3, L=0, W=4, P=2.5, pi=0.3, a0=0.0, tau=0.8)
print("kappa", g.k, "cond A: 2tau > k(1-a0):", 2*g.tau, ">", g.k*(1-g.a0))
# global concavity of V_c + tau H for all c<=1-a0
ys = np.linspace(1e-4, 1-1e-4, 20001)
print("max second derivative:", max(2*(1-g.a0)*g.k - g.tau/(ys*(1-ys))))
mo = g.mo(); print("m_o", mo, "UpsH", g.UpsH(), "Kbar", g.Kbar(), "varsigma", g.varsigma(), "Kbar/vs", g.Kbar()/g.varsigma())
for n in [1, 2, 5, 10, 50, 200]:
    w = np.array([1+k/n**2 for k in range(1, n+1)]); w /= w.sum()
    m, xs = groups_eq(g, w)
    H = (w**2).sum()
    print(n, "H", round(H,4), "excess", round(m-mo,5), "ratio", round((m-mo)/H,4), "bound ok", m-mo <= g.Kbar()/g.varsigma()*H+1e-12)
# random multi-group equilibria with rest mass: check (iv)
rng = np.random.default_rng(1); worst = 0
for _ in range(2000):
    n = rng.integers(1, 8); w = rng.dirichlet(np.ones(n)) * rng.uniform(0.05, 1)
    rest = 1 - w.sum(); m, xs = groups_eq(g, w, rest)
    worst = max(worst, (m-mo)/((w**2).sum()))
print("max ratio over random equilibria", worst, "vs Kbar/varsigma", g.Kbar()/g.varsigma())
