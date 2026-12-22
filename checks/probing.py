"""Numerical illustration for Section 7 (the incentives to probe).
Theorem (mixed play: perpetual small probes) and Proposition (pure play: a patient designer).

Game: Chicken, (R,L,W,P) = (3,1,4,0), so kappa = -2; strangers cooperate with probability sigma = 0.9.
With theta = c_0 unknown, a_0 = 0 and w = theta*y + (1-theta)*sigma the partner's cooperation rate,
the lineage earns Pi(y;theta) = P + w(W-P) + y(L-P) + kappa*y*w = const + g(theta) y + theta kappa y^2,
g(theta) = theta(W-P) + (L-P) + (1-theta) sigma kappa.  The optimum is y*(theta) = g/(2 theta |kappa|)
when that is in [0,1], and 1 when g >= 2 theta |kappa|.

Part A (mixed play): Theta = [0.25, 0.35], sigma_Z = 0.05; y* runs from 0.650 to 0.879 (eps = 0.12).
  no probes: play y*(prior mean) for ever; probes: delta_t = dbar (t+1)^(-1/4), clipped least squares,
  certainty-equivalent play.  Reports the growth exponent of worst-case regret and the bound of part (ii).
Part B (pure play): Theta = {0.3, 0.6}, sigma_Z = 0.2; pure C is optimal under 0.6 and not under 0.3.
  Full keyed switches until the log-likelihood ratio leaves [-log tbar, log tbar], then commit.
  Reports regret / log tbar and the lower bound g_C sigma_Z^2/(theta_hi-theta_lo)^2 of part (ii).
Run: python3 checks/probing.py   (about 10 seconds; seed fixed)"""
import numpy as np

R, L, W, P = 3.0, 1.0, 4.0, 0.0
kap = R + P - L - W
sigma = 0.9
g = lambda th: th * (W - P) + (L - P) + (1 - th) * sigma * kap
def ystar(th):
    return np.clip(g(th) / (2 * th * abs(kap)), 0.0, 1.0)
def Pi(y, th):
    return g(th) * y + th * kap * y * y
def regret_pair(yp, ym, th):
    return Pi(ystar(th), th) - 0.5 * (Pi(yp, th) + Pi(ym, th))

rng = np.random.default_rng(20261216)

# ---------------- Part A ----------------
sZ = 0.05
lo, hi = 0.25, 0.35
runs, tbar, dbar = 200, 20000, 0.24           # dbar <= 2*eps with eps = 0.12
k = np.arange(1, tbar + 1)
delta = dbar * k ** (-0.25)
checkpoints = [500, 1000, 2000, 5000, 10000, 20000]

def run_probe(th):
    eps = rng.standard_normal((runs, tbar))
    Z = th * delta + sZ * eps
    num = np.cumsum(Z * delta, axis=1); den = np.cumsum(delta ** 2)
    est = np.empty((runs, tbar)); est[:, 0] = 0.5 * (lo + hi)
    est[:, 1:] = np.clip(num[:, :-1] / den[:-1], lo, hi)     # data of earlier periods only
    yb = ystar(est)
    r = regret_pair(yb + delta / 2, yb - delta / 2, th)
    return np.cumsum(r, axis=1).mean(axis=0)

def run_noprobe(th):
    y0 = ystar(0.5 * (lo + hi))
    return np.cumsum(np.full(tbar, regret_pair(y0, y0, th)))

thetas = [0.25, 0.275, 0.30, 0.325, 0.35]
probe = np.max([run_probe(th) for th in thetas], axis=0)
nopr = np.max([run_noprobe(th) for th in thetas], axis=0)
slope = lambda c: np.polyfit(np.log(checkpoints), np.log([c[t - 1] for t in checkpoints]), 1)[0]
M_Pi = 2 * hi * abs(kap); L2 = 0.2 / lo ** 2      # y*(theta) = 1.45 - 0.2/theta here, so y*' = 0.2/theta^2
bound = lambda t: (M_Pi * dbar ** 2 / 4 + M_Pi * L2 ** 2 * sZ ** 2 / dbar ** 2) * np.sqrt(t) + 1.5 * M_Pi * L2 ** 2 * (hi - lo) ** 2
print("Part A: worst case over theta in", thetas, f"({runs} runs)")
for t in checkpoints:
    print(f"  tbar={t:6d}  regret without probes={nopr[t-1]:9.2f}   with probes={probe[t-1]:7.3f}   bound (ii)={bound(t):9.1f}")
print(f"  growth exponent: without probes {slope(nopr):.2f}, with probes {slope(probe):.2f}")

# ---------------- Part B ----------------
sZ = 0.2
tlo, thi = 0.3, 0.6
gC = g(thi) - 2 * thi * abs(kap)              # slope of Pi(.;theta_hi) at 1 (Pi concave)
mu = (thi - tlo) ** 2 / (2 * sZ ** 2)
lower = gC * sZ ** 2 / (thi - tlo) ** 2
print(f"Part B: y*(lo)={ystar(tlo):.3f}, y*(hi)={ystar(thi):.3f}, g_C={gC:.3f}, lower bound under hi = {lower:.3f} log tbar")
def sprt(th, tbar, runs=20000, nmax=400):
    eps = rng.standard_normal((runs, nmax))
    Zs = th + sZ * eps                                   # delta = 1 on probe rounds
    inc = (thi - tlo) * (2 * Zs - thi - tlo) / (2 * sZ ** 2)
    Lam = np.cumsum(inc, axis=1); Lg = np.log(tbar)
    out = np.abs(Lam) >= Lg
    N = np.where(out.any(axis=1), out.argmax(axis=1) + 1, nmax)
    N = np.minimum(N, tbar)
    final = Lam[np.arange(runs), N - 1]
    commit = np.where(final >= Lg, ystar(thi), ystar(tlo))
    probe_cost = regret_pair(1.0, 0.0, th)
    reg = N * probe_cost + (tbar - N) * regret_pair(commit, commit, th)
    return reg.mean(), N.mean(), (commit != ystar(th)).mean()
for tb in [10 ** 3, 10 ** 4, 10 ** 5, 10 ** 6]:
    a = sprt(tlo, tb); b = sprt(thi, tb)
    print(f"  tbar={tb:8d}  regret/log tbar: lo {a[0]/np.log(tb):.3f} (rounds {a[1]:.1f}, wrong {a[2]:.1e})   "
          f"hi {b[0]/np.log(tb):.3f} (rounds {b[1]:.1f}, wrong {b[2]:.1e})")
