"""Exact-arithmetic check of the endpoint Christoffel function for Jacobi weights, used in the proof of
Lemma `lem:ball` (nonnegative polynomials on a ball):

    lambda_k(u^a (1-u)^b ; 0) = Gamma(a+1) Gamma(a+2) Gamma(k+1) Gamma(k+b+1) / ( Gamma(k+a+b+2) Gamma(k+a+2) ),

where lambda_k(w; 0) = min { int_0^1 p(u)^2 w(u) du : deg p <= k, p(0) = 1 }.
Integer a, b >= 0, so all moments are rational; the minimum is 1 / (M^{-1})_{00} with M the (k+1) x (k+1) moment matrix.
Run:  python3 jacobi_endpoint.py
"""
from fractions import Fraction
from math import factorial

def beta(p, q):                      # B(p, q) for positive integers
    return Fraction(factorial(p - 1) * factorial(q - 1), factorial(p + q - 1))

def lam_exact(a, b, k):
    k = k + 1                        # polynomials of degree <= k have k+1 coefficients
    M = [[beta(a + i + j + 1, b + 1) for j in range(k)] for i in range(k)]
    # solve M z = e_0 by Gauss-Jordan elimination over the rationals
    A = [row[:] + [Fraction(int(i == 0))] for i, row in enumerate(M)]
    for c in range(k):
        piv = next(r for r in range(c, k) if A[r][c] != 0)
        A[c], A[piv] = A[piv], A[c]
        A[c] = [v / A[c][c] for v in A[c]]
        for r in range(k):
            if r != c and A[r][c] != 0:
                f = A[r][c]
                A[r] = [vr - f * vc for vr, vc in zip(A[r], A[c])]
    return 1 / A[0][k]

def lam_formula(a, b, k):            # Gamma(n+1) = n!
    return Fraction(factorial(a) * factorial(a + 1) * factorial(k) * factorial(k + b),
                    factorial(k + a + b + 1) * factorial(k + a + 1))

if __name__ == "__main__":
    n = 0
    for a in range(0, 5):
        for b in range(0, 5):
            for k in range(0, 9):
                assert lam_exact(a, b, k) == lam_formula(a, b, k), (a, b, k, lam_exact(a, b, k), lam_formula(a, b, k))
                n += 1
    print("endpoint Christoffel formula holds exactly in", n, "cases (a, b = 0..4, k = 0..8)")
