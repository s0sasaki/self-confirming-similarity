"""Numerical checks for Section 4.6 (how fast rematching disciplines cooperation).
Game of Example 2: (R,L,W,P)=(3,0,5,1), pi=0.3, a0=0, c0=0.3, tau=0.25.
Part 1: Theorem (sharp constant), exogenous Beta(2,3) strangers.
Part 2: frontier identity, overlap below the frontier, and Theorem (frontier of an equilibrium)(ii)."""
import numpy as np
from scipy.special import roots_legendre, roots_jacobi, gammaln
from scipy.optimize import brentq

R, L, W, P = 3.0, 0.0, 5.0, 1.0
pi_, a0, c0, tau = 0.3, 0.0, 0.3, 0.25
kap = R + P - L - W
G = a0 * (R - P) + (1 - a0) * (L - P)
h = lambda x: (W - P) + kap * x
logit = lambda x: np.log(x / (1 - x))

def phi(x, m):  # h(x)(c* - c0)
    g0 = G + kap * (c0 * x + (1 - pi_) * m)
    return tau * logit(x) - g0 - c0 * h(x)

def cstar(x, m):
    g0 = G + kap * (c0 * x + (1 - pi_) * m)
    return (tau * logit(x) - g0) / h(x)

def xhat(m):
    return brentq(lambda x: phi(x, m), 1e-12, 1 - 1e-12)

def lanczos(nodes, wts, n):
    """orthonormal recurrence coefficients for discrete measure (Stieltjes)"""
    N = len(nodes)
    p_prev = np.zeros(N); p = np.ones(N) / np.sqrt(wts.sum())
    al, be = [], [0.0]
    for k in range(n + 1):
        a = np.sum(wts * nodes * p * p); al.append(a)
        q = (nodes - a) * p - be[-1] * p_prev
        b = np.sqrt(np.sum(wts * q * q)); be.append(b)
        p_prev, p = p, q / b
    return np.array(al), np.array(be), 1 / np.sqrt(wts.sum())

def christoffel(nodes, wts, n, S):
    if wts.sum() <= 0: return np.inf
    al, be, p0 = lanczos(nodes, wts, n)
    S = np.atleast_1d(S).astype(float)
    pm = np.zeros_like(S); p = np.full_like(S, p0); K = p ** 2
    for k in range(n):
        q = ((S - al[k]) * p - be[k] * pm) / be[k + 1]
        pm, p = p, q; K = K + p ** 2
    return 1 / K

def LamT(nodes, wts, T, S):
    m = T // 2; S = np.atleast_1d(S); w = S * (1 - S)
    if T % 2 == 0:
        a = christoffel(nodes, wts, m, S)
        b = christoffel(nodes, wts * nodes * (1 - nodes), m - 1, S) / w if m >= 1 else np.inf
    else:
        a = christoffel(nodes, wts * nodes, m, S) / S
        b = christoffel(nodes, wts * (1 - nodes), m, S) / (1 - S)
    return np.minimum(a, b)

# ---------- Part 1: exogenous Beta(2,3) strangers (Theorem: sharp constant) ----------
gx, gw = roots_legendre(3000); gx = (gx + 1) / 2; gw = gw / 2
dens = 12 * gx * (1 - gx) ** 2
bw = gw * dens
m = 0.4
xh = xhat(m)
grid = np.linspace(xh, 0.999, 4000)
gamma = tau / (xh * (1 - xh)) - 2 * kap * c0
v = 12 * xh * (1 - xh) ** 2
A = 2 * np.pi * (1 - pi_) * h(xh) * v * np.sqrt(xh * (1 - xh)) / gamma
print(f"xhat={xh:.4f} gamma={gamma:.4f} A={A:.3f}")
for T in [1, 2, 4, 8, 16, 32, 64, 128, 256]:
    ell = LamT(gx, bw, T, grid)
    ok = (phi(grid, m) <= (1 - pi_) * h(grid) * ell) & (cstar(grid, m) >= 0) & \
         (2 * kap * cstar(grid, m) * grid * (1 - grid) < tau)
    xb = grid[ok].max()
    print(f"T={T:4d}  xbar_T={xb:.4f}  T*(xbar-xhat)={T*(xb-xh):.3f}")


# large T: fine grid near xhat
grid2 = np.linspace(xh, xh + 0.05, 20001)
for T in [512, 1024]:
    ell = LamT(gx, bw, T, grid2)
    ok = (phi(grid2, m) <= (1 - pi_) * h(grid2) * ell)
    xb = grid2[ok].max()
    print(f"T={T:4d}  xbar_T={xb:.4f}  T*(xbar-xhat)={T*(xb-xh):.3f}")

def power_law(b, delta, alpha, n=400):
    # density ∝ (b-y)^alpha on [b-delta,b]; Gauss–Jacobi in u=(b-y)/delta with weight u^alpha
    u, wu = roots_jacobi(n, 0.0, alpha)  # weight (1-t)^0 (1+t)^alpha on [-1,1]
    t = (u + 1) / 2                       # weight ∝ t^alpha on [0,1]
    y = b - delta * t
    w = wu / wu.sum()
    return y, w

def lam_even_exact(N, alpha):
    return np.exp(2 * (gammaln(alpha + 2) + gammaln(N + 1) - gammaln(N + alpha + 2)))

print("frontier identity: Lambda_T(Xi;b) vs lambda_N(Xi;b) vs Gamma formula")
for alpha in [0.0, 1.0, -0.5]:
    y, w = power_law(0.5, 0.2, alpha)
    for T in [4, 10, 11, 20, 21]:
        N = T // 2
        LT = LamT(y, w, T, 0.5)[0]
        lN = christoffel(y, w, N, 0.5)[0]
        print(f"alpha={alpha:4.1f} T={T:3d}  Lambda_T={LT:.6e}  lambda_N={lN:.6e}  exact={lam_even_exact(N,alpha):.6e}")

print("\naffine monotonicity ell_T(x) >= ((x-a)/L)^(1+alpha) ell_T(b)")
for alpha in [0.0, 1.0, -0.5]:
    b, d = 0.5, 0.2; y, w = power_law(b, d, alpha)
    xs = np.linspace(b - d + 1e-3, b, 400)
    for T in [6, 15, 30]:
        lx = LamT(y, w, T, xs); lb = LamT(y, w, T, b)[0]
        ratio = lx / (((xs - (b - d)) / d) ** (1 + alpha) * lb)
        print(f"alpha={alpha:4.1f} T={T:3d} min ratio = {ratio.min():.4f}   min ell_T(x)/ell_T(b) on [b-d/10,b] = {(lx[xs>b-d/10]/lb).min():.4f}")

def frontier(alpha, delta, Ts):
    mshift = delta * (alpha + 1) / (alpha + 2)
    D = lambda b: b - xhat(b - mshift)
    bstar = brentq(D, 0.1, 0.9)
    xs_ = bstar
    gam = tau / (xs_ * (1 - xs_)) - 2 * kap * c0
    K = (1 - pi_) * h(xs_) / gam
    def ok(b, T):
        y, w = power_law(b, delta, alpha)
        mm = b - mshift
        xs = np.linspace(b - delta, b, 1201)
        ell = LamT(y, w, T, xs); cs = cstar(xs, mm)
        return np.all((cs >= 0) & (cs <= c0 + (1 - pi_) * ell + 1e-15) & (2 * kap * cs * xs * (1 - xs) < tau))
    for T in Ts:
        lo, hi = bstar, bstar + 0.3
        for _ in range(45):
            mid = (lo + hi) / 2
            lo, hi = (mid, hi) if ok(mid, T) else (lo, mid)
        y, w = power_law(lo, delta, alpha)
        lb = LamT(y, w, T, lo)[0]
        print(f"alpha={alpha:4.1f} T={T:3d} excess={D(lo):.3e}  excess/ell_T(b)={D(lo)/lb:.4f}  "
              f"T^(2(1+a))*excess={T**(2*(1+alpha))*D(lo):.4f}")
    print(f"   predicted excess/ell_T(b) -> K = (1-pi)h/phi' = {K:.4f};  T^(2(1+a)) limit = {K*4**(1+alpha)*np.exp(2*gammaln(alpha+2)):.4f}")

print("\nequilibrium frontier, power-law populations")
frontier(0.0, 0.1, [4, 8, 16, 32, 64, 128])
frontier(1.0, 0.1, [4, 8, 16, 32, 64])
frontier(-0.5, 0.1, [4, 8, 16, 32, 64, 128])

# draft 11: crowded frontiers. The constant of part (ii) is attained at alpha=-0.25 and -0.5, not at -0.6 or -0.75.
frontier(-0.25, 0.1, [8, 16, 32, 64, 128, 256])
frontier(-0.6, 0.1, [8, 16, 32, 64, 128, 256])
frontier(-0.75, 0.1, [8, 16, 32, 64, 128, 256])
