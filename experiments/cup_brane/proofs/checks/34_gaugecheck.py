#!/usr/bin/env python3
"""
34 -- is a seeded "wrong" diagonal space a gauge transform of the input?  (needed to judge the wrong-D controls)

The control replaces the rule space D(T) at a covered type T by flip_U . D(T) (the sign of the 2-cycle through U changed).
This is a GAUGE change of the input (hence undetectable in principle) iff there is an arrow sign change eps with
s_e = eps(a) + eps(a') on every edge e = {a, a'} such that
  * at every KNOWN type X != T, s is constant on every matroid component of D(X) (D(X) preserved), and
  * at T, s + [edge = {T,U}] is constant on every component of D(T) (D(T) mapped onto flip_U . D(T)).
(Unknown types impose nothing: their D is an unknown of the problem.)  GF(2) parity union-find on the edges.
Products-free (cartan + rule files).

    python3 34_gaugecheck.py CASE T U
"""
import os
import sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import importlib  # noqa: E402
L = importlib.import_module("34_lib")


def main():
    case, T, U = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
    C = L.Case(case)
    edges = sorted(set((min(a, b), max(a, b)) for (a, b) in C.arrows))
    eidx = {e: i for i, e in enumerate(edges)}
    S = L.Solver(len(edges))

    def e(x, y):
        return eidx[(min(x, y), max(x, y))]
    for X in range(C.n):
        if not C.known(X):
            continue
        for comp in C.comps(X):
            for u, u2 in zip(comp, comp[1:]):
                rhs = 0
                if X == T:
                    rhs = (1 if u == U else 0) ^ (1 if u2 == U else 0)
                S.add([e(X, u), e(X, u2)], rhs)
    # a singleton component {U} at T: the flip must come from s_{T,U} itself -- no constraint needed (free)
    feasible = (S.inconsistent == 0)
    print("%s: flip of the 2-cycle (%d, %d) in D(%d): %s" % (
        case, T, U, T, "a GAUGE change of the input (undetectable in principle)" if feasible else
        "NOT a gauge change of the input (a genuine error)"))


if __name__ == "__main__":
    main()
