"""T^2 Lambda_T(sigma;1) -> 4 v(1): Christoffel functions at x=1 by the discretised Stieltjes procedure."""
import numpy as np
from numpy.polynomial.legendre import leggauss
def stieltjes_christoffel(nodes, w, x0, nmax):
    # orthonormal recurrence for the discrete measure sum w_i delta_{nodes_i}; returns lambda_n(x0), n=0..nmax
    p_prev = np.zeros_like(nodes); p = np.ones_like(nodes) / np.sqrt(w.sum())
    q_prev, q = 0.0, 1 / np.sqrt(w.sum()); b_prev = 0.0; K = [q**2]
    for n in range(nmax):
        a = np.sum(w * nodes * p * p)
        r = (nodes - a) * p - b_prev * p_prev; rq = (x0 - a) * q - b_prev * q_prev
        b = np.sqrt(np.sum(w * r * r))
        p_prev, p = p, r / b; q_prev, q = q, rq / b; b_prev = b
        K.append(K[-1] + q**2)
    return 1 / np.array(K)
t, gw = leggauss(3000); x = (t + 1) / 2; gw = gw / 2           # Gauss-Legendre on [0,1]
def measure(v, atoms=()):
    nodes = np.concatenate([x, [a for a, _ in atoms]]); w = np.concatenate([gw * v(x), [m for _, m in atoms]])
    return nodes, w
cases = {
  'uniform, v(1)=1': (lambda s: np.ones_like(s), ()),
  'v=2x, atom at 0.3, v(1)=2': (lambda s: 2 * s, ((0.3, 0.2),)),
  'v=3(1-x)^2+0.5 (v(1)=0.5), atoms 0.1,0.6': (lambda s: 3 * (1 - s) ** 2 + 0.5, ((0.1, 0.3), (0.6, 0.1))),
  'v=1+sin(8x) near 1 (v(1)=%.3f)' % (1 + np.sin(8)): (lambda s: 1 + np.sin(8 * s), ()),
}
for name, (v, atoms) in cases.items():
    nodes, w = measure(v, atoms)
    lam = stieltjes_christoffel(nodes, w, 1.0, 400)
    lamx = stieltjes_christoffel(nodes, w * nodes, 1.0, 400)
    out = []
    for T in (20, 80, 200, 400, 801):
        m = T // 2
        L = lam[m] if T % 2 == 0 else lamx[m]
        out.append('T=%d: %.4f' % (T, T * T * L))
    print(name, '| target', 4 * v(np.array([1.0]))[0], '|', ', '.join(out))
