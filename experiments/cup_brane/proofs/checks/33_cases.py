#!/usr/bin/env python3
"""
33 -- the project's six cases, every alphabet order: the criterion of Theorem 33.5,
    29.A holds  <=>  dim e(l(gamma)<m>) L_gamma^{o m} = prod_k (m a_k)!  for every non-simple root gamma and m >= 1
                     with m*gamma <= nu,
checked by DIRECT count (word_power_count, KL shuffle lemma at q = 1) for all such (gamma, m), with the cuspidal
characters of 33_lib (certified: Serre relations, positivity, palindromic, max word, normalisation).
nu = omega + omega* in simple-root coordinates (inverse Cartan matrix).  Pure python3; no project imports.
    python3 33_cases.py [CASE ...]        (default: all six)
"""
import sys, os, time, itertools, importlib
from fractions import Fraction
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
L = importlib.import_module("33_lib")

CASES = {"A5_w3": ("A", 5, 3, 3), "D5_w5": ("D", 5, 5, 4), "A6_w3": ("A", 6, 3, 4), "D6_w6": ("D", 6, 6, 6),
         "E6_w1": ("E", 6, 1, 6), "A7_w4": ("A", 7, 4, 4)}


def fundamental(C, n, k):
    """omega_k in simple-root coordinates: solve C x = e_k (C symmetric) exactly"""
    A = [[Fraction(C[i][j]) for j in range(1, n + 1)] + [Fraction(1 if i == k else 0)] for i in range(1, n + 1)]
    for c in range(n):
        p = next(r for r in range(c, n) if A[r][c] != 0)
        A[c], A[p] = A[p], A[c]
        piv = A[c][c]
        A[c] = [x / piv for x in A[c]]
        for r in range(n):
            if r != c and A[r][c] != 0:
                f = A[r][c]
                A[r] = [x - f * y for x, y in zip(A[r], A[c])]
    return [A[i][n] for i in range(n)]


def nu_of(t, n, k, ks):
    C = L.cartan(t, n)
    w1, w2 = fundamental(C, n, k), fundamental(C, n, ks)
    nu = [w1[i] + w2[i] for i in range(n)]
    assert all(x.denominator == 1 for x in nu)
    return tuple(int(x) for x in nu)


def main():
    names = sys.argv[1:] or list(CASES)
    for name in names:
        t, n, k, ks = CASES[name]
        nu = nu_of(t, n, k, ks)
        T0 = time.time()
        S0 = L.System(t, n, tuple(range(1, n + 1)))
        pairs = [(r, m) for r in S0.roots if sum(r) > 1 for m in range(1, 20)
                 if all(m * r[j] <= nu[j] for j in range(n))]
        mmax = max(m for _, m in pairs)
        bad = []
        nchk = 0
        for o in itertools.permutations(range(1, n + 1)):
            S = L.System(t, n, o)
            need = sorted(set(r for r, _ in pairs), key=sum)
            S.compute_all()
            for r, m in pairs:
                l = S.lyn[r]
                ch = S.cusp[r]
                if m == 1:
                    L.serre_check(S, ch)
                    assert L.integrality_unit_check(ch), ("normalisation not certified", o, r)
                cnt = L.word_power_count(ch, L.letterwise(l, m), m)
                nchk += 1
                if cnt != L.fact_runs(L.letterwise(l, m)):
                    bad.append((o, r, l, m, cnt))
        print("%s: nu = %s; (gamma, m) pairs with gamma non-simple, m*gamma <= nu: %d (max m = %d); orders: all %d; "
              "checks: %d; failures: %d %s; %.1fs" % (name, nu, len(pairs), mmax, len(list(itertools.permutations(
                  range(1, n + 1)))), nchk, len(bad), bad[:3], time.time() - T0), flush=True)


if __name__ == "__main__":
    main()
