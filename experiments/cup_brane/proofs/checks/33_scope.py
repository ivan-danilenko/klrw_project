#!/usr/bin/env python3
"""
33 -- scope of Theorem 33.0(b)(i): for a minuscule case (g, omega), list the non-simple positive roots gamma with
2*gamma <= nu (the only roots that can occur with multiplicity >= 2 in a Kostant partition of some beta <= nu) and check
the hypothesis of Proposition 33.11: every such gamma has all simple-root coefficients <= 2 and at most ONE equal to 2.
    python3 33_scope.py
"""
import sys, os, importlib
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
L = importlib.import_module("33_lib")
Cs = importlib.import_module("33_cases")


def star(t, n, k):
    if t == "A":
        return n + 1 - k
    if t == "D":
        if n % 2 == 1 and k in (n - 1, n):
            return 2 * n - 1 - k
        return k
    if t == "E" and n == 6:
        return {1: 6, 6: 1, 3: 5, 5: 3, 2: 2, 4: 4}[k]
    return k


def main():
    cases = [("A", n, k) for n in range(1, 10) for k in range(1, n + 1)]
    cases += [("D", n, k) for n in range(4, 13) for k in (1, n - 1, n)]
    cases += [("E", 6, 1), ("E", 6, 6), ("E", 7, 7)]
    for t, n, k in cases:
        nu = Cs.nu_of(t, n, k, star(t, n, k))
        C = L.cartan(t, n)
        roots = L.positive_roots(C)
        rep = [r for r in roots if sum(r) > 1 and all(2 * r[j] <= nu[j] for j in range(n))]
        bad = [r for r in rep if max(r) > 2 or sum(1 for x in r if x == 2) > 1]
        ok = not bad
        if t != "A" or not ok:
            print("%s%d omega_%d: nu = %s; non-simple roots with 2*gamma <= nu: %d; hypothesis of Prop. 33.11 %s %s" % (
                t, n, k, nu, len(rep), "HOLDS" if ok else "FAILS for", bad[:4]))
    print("type A: all roots multiplicity-free (hypothesis holds trivially)")


if __name__ == "__main__":
    main()
