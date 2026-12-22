"""Section 10 (what self-play learns): Monte Carlo check of
E[g] = Lambda [a_t d + c_t A y + omega c_t A^T y + (1 - pi_t) A sigma],  Lambda = diag(y) - y y^T,
for the score-function estimator g = [grad log y(a1) + omega 1{private-seed copy} grad log y(a2)] A[a1, a2]
in logit coordinates (grad log y(a) = e_a - y). Run: python3 checks/selfplay.py"""
import numpy as np

rng = np.random.default_rng(20261206)
k = 3
A = rng.normal(size=(k, k)); d = np.diag(A)
y = rng.dirichlet(np.ones(k)); sigma = rng.dirichlet(np.ones(k))
pi_t, rho_t = 0.4, 0.3
a_t, c_t = pi_t * rho_t, pi_t * (1 - rho_t)
Lam = np.diag(y) - np.outer(y, y)
n = 2_000_000
E = np.eye(k)
for omega in [0.0, 0.5, 1.0]:
    a1 = rng.choice(k, n, p=y)
    u = rng.random(n)
    kind = np.where(u < a_t, 0, np.where(u < pi_t, 1, 2))      # 0 seed copy, 1 private copy, 2 stranger
    a2 = np.where(kind == 0, a1, np.where(kind == 1, rng.choice(k, n, p=y), rng.choice(k, n, p=sigma)))
    r = A[a1, a2]
    g = (E[a1] - y) * r[:, None] + omega * (kind == 1)[:, None] * (E[a2] - y) * r[:, None]
    mc, se = g.mean(0), g.std(0) / np.sqrt(n)
    th = Lam @ (a_t * d + c_t * A @ y + omega * c_t * A.T @ y + (1 - pi_t) * A @ sigma)
    print(f"omega={omega}: max |MC - formula| = {np.max(abs(mc - th)):.2e}  (max 3 s.e. = {3*se.max():.2e})")
