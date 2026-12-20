#!/usr/bin/env python3
"""
One number field for the Spectre's inflation and the ribbon word (ROADMAP Stage 13b).

  * The Spectre inflation acts on the 4D lift by a matrix with characteristic polynomial x^4 - 8 x^2 + 1 (the
    block of spectre-monotile-py/lift4d_matrix.py); its expanding eigenvalue is lambda = (sqrt6 + sqrt10) / 2 and
    lambda^2 = 4 + sqrt15, the fundamental unit of Q(sqrt15).  The splitting field is K = Q(sqrt6, sqrt10).
  * The ribbon word of Stages 10f-10i grows over two levels by the matrices [[2,3],[5,8]] and [[3,4],[5,7]], both
    with eigenvalue 5 + 2 sqrt6 = (sqrt2 + sqrt3)^2, the fundamental unit of Q(sqrt6), and its slope
    alpha = 2 - 2 sqrt6 / 3 lies in Q(sqrt6).  So Q(sqrt6) is a subfield of K: the ribbon lives in the inflation's
    field.  The third quadratic subfield, Q(sqrt10), with fundamental unit 3 + sqrt10 of norm -1, has not appeared
    in any computation of this repository.
  * Frobenius.  Gal(K/Q) = (Z/2)^2 and the Frobenius of an unramified prime p is ((6/p), (10/p)).  The period of the
    ribbon matrices mod p divides p - (6/p) (the first coordinate); the period of the inflation block mod p divides
    p - 1, p + 1, 2(p + 1) or 2(p - 1) according to the pair (spectre-monotile-py/spectre_frobenius.py, all primes
    below 2000); (6/p)(10/p) = (15/p); the ramified primes are 2, 3, 5 for K and 2, 3 for the ribbon.

All Exact (sympy, integer matrices).  Usage: python3 inflation_field.py [--tests]
"""
import json
import os
import sys

import sympy as sp
from sympy import Matrix, legendre_symbol, primerange, sqrt

HERE = os.path.dirname(os.path.abspath(__file__))
x = sp.symbols("x")
INFLATION = Matrix([[0, 0, 0, -1], [1, 0, 0, 0], [0, 1, 0, 8], [0, 0, 1, 0]])      # companion of x^4 - 8x^2 + 1
RIBBON = {"even": Matrix([[2, 3], [5, 8]]), "odd": Matrix([[3, 4], [5, 7]])}
LAMBDA = (sqrt(6) + sqrt(10)) / 2
UNITS = {6: 5 + 2 * sqrt(6), 10: 3 + sqrt(10), 15: 4 + sqrt(15)}


def norm(a, d):
    """Norm from Q(sqrt d) of a + b sqrt d."""
    b = sp.expand(a).coeff(sqrt(d))
    a0 = sp.expand(a - b * sqrt(d))
    return sp.simplify(a0 ** 2 - d * b ** 2)


def order_mod(M, p):
    n = M.shape[0]
    I = sp.eye(n)
    for d in sorted(sp.divisors(2 * (p * p - 1))):
        P = sp.eye(n)
        B, e = M.applyfunc(lambda v: v % p), d
        while e:
            if e & 1:
                P = (P * B).applyfunc(lambda v: v % p)
            B = (B * B).applyfunc(lambda v: v % p)
            e >>= 1
        if P == I:
            return d
    return None


def analyse(p_max=600):
    out = {}
    out["lambda_minpoly"] = str(sp.minimal_polynomial(LAMBDA, x))
    out["lambda_squared"] = str(sp.nsimplify(sp.expand(LAMBDA ** 2)))
    out["unit_norms"] = {d: int(norm(u, d)) for d, u in UNITS.items()}
    out["ribbon_eigenvalue"] = str(sp.factor(RIBBON["even"].charpoly(x).as_expr()))
    out["ribbon_unit_is_sqrt2_plus_sqrt3_squared"] = sp.expand((sqrt(2) + sqrt(3)) ** 2 - UNITS[6]) == 0
    viol = []
    for k, M in RIBBON.items():
        for p in primerange(5, p_max):
            o = order_mod(M, p)
            if (p - legendre_symbol(6, p)) % o:
                viol.append((k, p))
    out["ribbon_period_violations"] = viol
    out["legendre_product"] = all(legendre_symbol(6, p) * legendre_symbol(10, p) == legendre_symbol(15, p) for p in primerange(7, 5000))
    disc = sp.discriminant(sp.Poly(x ** 4 - 8 * x ** 2 + 1, x))
    out["inflation_disc_primes"] = sorted(sp.factorint(abs(disc)))
    out["ribbon_disc_primes"] = sorted(sp.factorint(abs(sp.discriminant(sp.Poly(RIBBON["even"].charpoly(x).as_expr(), x)))))
    return out


def run_tests():
    r = analyse()
    assert r["lambda_minpoly"] == "x**4 - 8*x**2 + 1" and r["lambda_squared"] == "sqrt(15) + 4"
    print("1. lambda = (sqrt6 + sqrt10)/2 has minimal polynomial x^4 - 8x^2 + 1, and lambda^2 = 4 + sqrt15")
    assert r["unit_norms"] == {6: 1, 10: -1, 15: 1}
    for M in RIBBON.values():
        assert M.det() == 1 and M.trace() == 10
    assert r["ribbon_unit_is_sqrt2_plus_sqrt3_squared"]
    print("2. the ribbon matrices have det 1, trace 10, eigenvalue 5 + 2 sqrt6 = (sqrt2 + sqrt3)^2; units of norm",
          r["unit_norms"], "for Q(sqrt6), Q(sqrt10), Q(sqrt15)")
    assert not r["ribbon_period_violations"] and r["legendre_product"]
    print("3. the period of both ribbon matrices mod p divides p - (6/p) for every prime 5 <= p < 600; (6/p)(10/p) = (15/p)")
    assert r["inflation_disc_primes"] == [2, 3, 5] and r["ribbon_disc_primes"] == [2, 3]
    print("4. ramified primes: 2, 3, 5 for the inflation, 2, 3 for the ribbon")
    print("all tests passed")
    return r


if __name__ == "__main__":
    r = run_tests()
    if "--tests" not in sys.argv:
        json.dump(r, open(os.path.join(HERE, "inflation_field.json"), "w"), indent=1, default=str)
        print("-> inflation_field.json")
