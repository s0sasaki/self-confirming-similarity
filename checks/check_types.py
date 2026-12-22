import sys; import os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from scipy.optimize import brentq
from v6lib import Game
g = Game(R=3, L=0, W=5, P=1, pi=0.3, a0=0.0, tau=0.25)
rng = np.random.default_rng(7)
def moF(th, f):
    return brentq(lambda m: m - sum(fj*g.xhat(m, tj) for tj, fj in zip(th, f)), 1e-9, 1-1e-9, xtol=1e-14)
worst_ratio = 0; viol = 0; worstH = 0
for trial in range(1500):
    J = rng.integers(1, 6)
    f = rng.dirichlet(np.ones(J)); th = rng.uniform(-0.5, 0.5, J)
    # each type atom splits into subgroups; each subgroup either saturated-inflated or deflated at a random point of its band
    groups = []  # (type, weight, mode, u)
    for j in range(J):
        s = rng.integers(1, 4); ws = rng.dirichlet(np.ones(s))*f[j]
        for w in ws:
            groups.append((th[j], w, rng.random() < 0.7, rng.random()))
    def positions(m):
        xs = []
        for tj, w, infl, u in groups:
            if infl:
                xs.append(g.xgroup(w, m, tj))
            else:   # deflated: belief c in [0,c0] -> x between xcheck_theta and xhat_theta
                xl = brentq(lambda x: g.h(x)*g.cstar(x, m, tj), 1e-13, 1-1e-13)
                xs.append(xl + u*(g.xhat(m, tj) - xl))
        return np.array(xs)
    wv = np.array([gr[1] for gr in groups])
    m = brentq(lambda m: m - wv @ positions(m), 1e-9, 1-1e-9, xtol=1e-14)
    xs = positions(m)
    # behaviour atoms (merge coincident x)
    atoms = {}
    for x, w in zip(np.round(xs, 12), wv): atoms[x] = atoms.get(x, 0) + w
    HXi = sum(v**2 for v in atoms.values()); HF = (f**2).sum()
    # symmetric rule check: coincident x with different types would violate; skip such draws
    if len(atoms) < len(groups): continue
    mF = moF(th, f)
    if HXi > HF + 1e-12: viol += 1
    worst_ratio = max(worst_ratio, (m - mF)/HF)
print("violations of H(Xi)<=H(F):", viol)
print("max (mean - m_oF)/H(F):", round(worst_ratio,4), " Kbar:", g.Kbar())
# sharpness: one saturated group per type atom
Kl = None
for trial in range(5):
    J = [1,2,4,8,20][trial]; f = np.ones(J)/J; th = np.linspace(-0.3, 0.3, J) if J>1 else np.zeros(1)
    m = brentq(lambda m: m - sum(fj*g.xgroup(fj, m, tj) for tj, fj in zip(th, f)), 1e-9, 1-1e-9)
    print("J", J, "excess over m_oF / H(F):", round((m - moF(th, f))/(f**2).sum(), 4))
