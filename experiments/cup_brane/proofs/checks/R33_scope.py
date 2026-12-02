#!/usr/bin/env python3
"""
R33 -- scope of 33 Thm 33.0(b)(i), recomputed with R33_lib only (own root systems, own omega, own nu = omega + omega*).
For every minuscule case of A_n (n <= 12), D_n (4 <= n <= 12), E_6, E_7: the non-simple roots gamma with 2 gamma <= nu,
the largest m with m gamma <= nu, and whether all of them satisfy the hypothesis of Prop. 33.11 (all coefficients <= 2,
at most one equal to 2).  Then the six project cases in detail.
    python3 R33_scope.py
"""
import sys, os, importlib
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
R = importlib.import_module("R33_lib")


def analyse(t, n, k):
    C = R.cartan(t, n)
    roots = R.positive_roots(C, n)
    nu = R.nu_of(t, n, k)
    rel = [r for r in roots if sum(r) > 1 and R.leq(tuple(2 * x for x in r), nu)]
    pairs = [(r, m) for r in rel for m in range(2, 50) if R.leq(tuple(m * x for x in r), nu)]
    bad = [r for r in rel if not (max(r) <= 2 and sum(1 for x in r if x == 2) <= 1)]
    mmax = max([m for _, m in pairs], default=1)
    pairs1 = [(r, m) for r in roots if sum(r) > 1 for m in range(1, 50) if R.leq(tuple(m * x for x in r), nu)]
    return nu, rel, pairs, bad, mmax, pairs1


def main():
    print("== all minuscule cases ==")
    for t, ns in (("A", range(1, 13)), ("D", range(4, 13)), ("E", (6, 7))):
        for n in ns:
            for k in R.minuscule(t, n):
                nu, rel, pairs, bad, mmax, _ = analyse(t, n, k)
                print("%s%d omega_%d nu=%s: #roots 2g<=nu: %d, max m %d, Prop33.11 hypothesis fails for %d%s" % (
                    t, n, k, nu, len(rel), mmax, len(bad), (" e.g. %s" % (bad[0],)) if bad else ""))
    print("== the six project cases ==")
    for name, (t, n, k) in (("sl6 w3", ("A", 5, 3)), ("D5 w5", ("D", 5, 5)), ("sl7 w3", ("A", 6, 3)),
                            ("D6 w6", ("D", 6, 6)), ("E6 w1", ("E", 6, 1)), ("sl8 w4", ("A", 7, 4))):
        nu, rel, pairs, bad, mmax, pairs1 = analyse(t, n, k)
        print("%s: nu=%s, non-simple roots with 2g<=nu: %d, (g,m>=2) pairs: %d, max m %d, (g,m>=1) pairs: %d, "
              "hypothesis fails: %d" % (name, nu, len(rel), len(pairs), mmax, len(pairs1), len(bad)))
        for r in rel:
            print("    ", r, "max m =", max(m for rr, m in pairs if rr == r))


if __name__ == "__main__":
    main()
