"""Proposition (finitely many lineages), kappa <= 0.
Random equilibria with N = 2..6 lineages, random deployment shares s_i, rho0 in [0, 1/2] and random
behavioural groupings. Each group k of lineages plays a common x_k; each lineage i in the group is
rationalised by c_i = c*(x_k) and needs 0 <= c_i <= c0i + (omega_k - s_i) (long-run identified set).
We draw a target coupling for each group inside the feasible range and solve for the population fixed point.
Checks: (a) sum_i s_i (x_i - xhat_i) <= (hbar/4tau)(sum_k omega_k^2 - sum_i s_i^2);
        (b) m - m_s^o <= C_s sum_i s_i (x_i - xhat_i)^+, C_s = max_i 1/(1 - L_i s_i), L_i = |kappa|/gamma_0i;
        (c) the correct-belief equilibrium is unique (fixed-point iteration from many starts).
Run: python3 checks/finite_lineages.py"""
import numpy as np
from scipy.optimize import brentq

R, L, W, P = 3, 0, 5, 1
k = R + P - L - W; hbar = max(W-P, R-L)
rng = np.random.default_rng(20261206)
lg = lambda x: np.log(x/(1-x))

def h(x): return (W-P) + k*x
def g0(x, a0, c0, M): return a0*(R-P) + (c0*x + M)*(R-W) + (1 - a0 - c0*x - M)*(L-P)
def resp(c, a0, c0, M, tau):
    """tau-response of a lineage that believes c, given M = sum_{j != i} s_j x_j (strictly concave case)"""
    return brentq(lambda x: tau*lg(x) - g0(x, a0, c0, M) - c*h(x), 1e-14, 1-1e-14, xtol=1e-15)

def correct_eq(s, a0, c0, tau, x0):
    x = x0.copy()
    for _ in range(4000):
        M = s @ x - s*x
        xn = np.array([resp(c0[i], a0[i], c0[i], M[i], tau) for i in range(len(s))])
        if np.max(abs(xn - x)) < 1e-13: return xn
        x = 0.5*x + 0.5*xn
    return x

worst_a = worst_b = -np.inf; ratio = 0; n_infl = 0; n_tot = 0; uniq_fail = 0
for trial in range(1800):
    N = rng.integers(2, 7); s = rng.dirichlet(np.ones(N)); rho0 = rng.uniform(0, 0.5)
    tau = rng.choice([0.1, 0.25, 0.5])
    a0 = s*rho0; c0 = s*(1-rho0)
    groups = rng.integers(0, rng.integers(1, N+1), N)          # random grouping
    labs = np.unique(groups); om = np.array([s[groups == g].sum() for g in labs])
    # each group: common x_k; members i need c*_i(x_k) in [0, c0i + om_k - s_i]
    u = rng.uniform(0, 1, len(labs))
    def members_ok(x):
        M = s @ x - s*x
        cs = np.array([(tau*lg(x[i]) - g0(x[i], a0[i], c0[i], M[i]))/h(x[i]) for i in range(N)])
        return cs, M
    # fixed point: group k plays the response of its *first* member to coupling c0 + u_k (om_k - s_first)
    x = np.full(N, 0.3)
    ok = True
    for _ in range(3000):
        M = s @ x - s*x; xn = x.copy()
        for gi, g in enumerate(labs):
            idx = np.where(groups == g)[0]; i = idx[0]
            c = c0[i] + u[gi]*(om[gi] - s[i])
            xn[idx] = resp(c, a0[i], c0[i], M[i], tau)
        if np.max(abs(xn - x)) < 1e-13: break
        x = 0.5*x + 0.5*xn
    else:
        ok = False
    if not ok: continue
    cs, M = members_ok(x)
    feas = np.all(cs >= -1e-10) and np.all(cs <= c0 + np.array([om[np.where(labs == groups[i])[0][0]] for i in range(N)]) - s + 1e-10)
    if not feas: continue
    n_tot += 1
    xh = np.array([resp(c0[i], a0[i], c0[i], M[i], tau) for i in range(N)])
    exc = x - xh
    if np.any(exc > 1e-9): n_infl += 1
    rhs_a = hbar/(4*tau)*((om**2).sum() - (s**2).sum())
    worst_a = max(worst_a, s @ exc - rhs_a)
    xo = correct_eq(s, a0, c0, tau, np.full(N, 0.5))
    for start in rng.uniform(0.01, 0.99, (3, N)):
        if np.max(abs(correct_eq(s, a0, c0, tau, start) - xo)) > 1e-8: uniq_fail += 1
    gam = 4*tau - 2*k*c0; Ls = abs(k)/gam*s; Cs = np.max(1/(1 - Ls))
    D = s @ x - s @ xo
    worst_b = max(worst_b, D - Cs*(s @ np.maximum(exc, 0)))
    if (om**2).sum() - (s**2).sum() > 1e-6: ratio = max(ratio, D/((om**2).sum() - (s**2).sum()))
print(f"equilibria {n_tot}, with an inflated lineage {n_infl}")
print(f"max violation (a): {worst_a:.2e}   max violation (b): {worst_b:.2e}   uniqueness failures: {uniq_fail}")
print(f"largest (m - m_s^o)/(sum omega^2 - sum s^2): {ratio:.3f}")
