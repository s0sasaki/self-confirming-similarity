import sys; import os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from v6lib import Game, groups_eq
from scipy.optimize import minimize_scalar
def analyse(g, label):
    mo = g.mo()
    def Ep(m):  # E'(m) = 1 - xhat'(m) = 1 + (1-pi)(-k)/phi'(xhat(m))
        return 1 - (1-g.pi)*g.k/g.dphi(g.xhat(m))
    def Rm(m):
        ws = np.linspace(1e-4, 1, 2000)
        xh = g.xhat(m)
        r = max((g.xgroup(w, m) - xh)/w for w in ws)
        # min of E' over [mo, m]
        Emin = min(Ep(s) for s in np.linspace(mo, m, 30))
        return r/Emin, r
    ms = np.linspace(mo, min(1-1e-6, mo + g.Kbar()/g.varsigma()), 60)
    vals = [Rm(m)[0] for m in ms]
    i = int(np.argmax(vals))
    print(label, "m_o", round(mo,4), "R(m_o)", round(vals[0],4), "Kunif=sup R", round(max(vals),4), "at m", round(ms[i],4),
          "UpsH", round(g.UpsH(),4), "Kbar/vs", round(g.Kbar()/g.varsigma(),4))
    return mo
g = Game(R=3, L=0, W=5, P=1, pi=0.3, a0=0.0, tau=0.25); analyse(g, "Ex2")
g2 = Game(R=3, L=0, W=4, P=2.5, pi=0.3, a0=0.0, tau=0.8); analyse(g2, "kpos")
