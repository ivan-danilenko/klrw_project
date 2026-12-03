#!/usr/bin/env python3
"""
R34 (referee of 34) -- own decision whether a seeded "wrong diagonal space" of 34's controls is a gauge change of the
input (task C).  Input of the run: D(X) from Rule 32.8 at the covered types (34_data/rule_CASE, read as data) and the
forced D = 0 / D = all; the control replaces D(T) by S_U D(T) (the sign of the 2-cycle through U flipped).
It is a gauge change iff some arrow sign change eps maps the input to the seeded input, i.e. iff the GF(2) system in the
edge parities s_e = eps_a + eps_a' (a, a' the two arrows of the edge e)
    s constant on every matroid component of every known D(X), X != T;   s + [e = {T,U}] constant on those of D(T)
is consistent (Lemma R34.1(b); bits and unknown D's are unknowns and absorb any eps).  Also prints the components.

    sage -python R34_gauge.py CASE T,U [T,U ...]
"""
import os
import sys
from fractions import Fraction

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import R34_lib as RL  # noqa: E402
import R34_brute as BR  # noqa: E402


def main():
    case = sys.argv[1]
    M = RL.Model(case)
    rule = RL.jl(os.path.join(HERE, "34_data", "rule_%s.json.gz" % case))["types"]
    D = {}
    for T in range(M.n):
        if M.dimD[T] == 0:
            D[T] = []
        elif M.dimD[T] == len(M.N[T]):
            D[T] = [{U: Fraction(1)} for U in M.N[T]]
    for Ts, e in rule.items():
        if e["covered"] and e["cert"]:
            D[int(Ts)] = [{e["nbrs"][i]: Fraction(c) for i, c in row} for row in e["ker"]]
    edges = sorted(set((min(a, b), max(a, b)) for (a, b) in M.arrows))
    eid = {e: i for i, e in enumerate(edges)}
    comps = {X: BR.comps(D[X], M.N[X]) for X in D}
    for spec in sys.argv[2:]:
        T, U = (int(x) for x in spec.split(","))
        eqs = []
        for X, cs in comps.items():
            for c in cs:
                for u, u2 in zip(c, c[1:]):
                    e1, e2 = eid[(min(X, u), max(X, u))], eid[(min(X, u2), max(X, u2))]
                    rhs = 0
                    if X == T and (u == U) != (u2 == U):
                        rhs = 1
                    eqs.append(([e1, e2], rhs))
        cons, _, rk = RL.gf2_solve(eqs, len(edges))
        cT = [c for c in comps.get(T, []) if U in c]
        cU = [c for c in comps.get(U, []) if T in c] if U in comps else "D(%d) unknown at the start" % U
        print("%s: flip of the 2-cycle (%d,%d) in D(%d): component of %d in D(%d): %s; component of %d in D(%d): %s; "
              "-> %s" % (case, T, U, T, U, T, cT, T, U, cU,
                         "GAUGE CHANGE of the input (undetectable)" if cons else "NOT a gauge change (genuine error)"))


if __name__ == "__main__":
    main()
