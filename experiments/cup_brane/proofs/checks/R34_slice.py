#!/usr/bin/env python3
"""
R34 (referee of 34) -- own computation of the gauge G_0 of 34 (arrow sign changes preserving the diagonal spaces known
at the start: Rule 32.8 at the covered types, D = 0 / D = all where forced) and of the dimension of its image on the
sign bits (= 34's slice size).  Components by RREF in reversed column order (Lemma R34.1); G_0 as a kernel (sage).

    sage -python R34_slice.py CASE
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
        if e["covered"] and e["cert"] and int(Ts) not in D:
            D[int(Ts)] = [{e["nbrs"][i]: Fraction(c) for i, c in row} for row in e["ker"]]
    A = M.aidx
    cons = []
    for T, rows in D.items():
        for c in BR.comps(rows, M.N[T]):
            for u, u2 in zip(c, c[1:]):
                cons.append([A[(T, u)], A[(u, T)], A[(T, u2)], A[(u2, T)]])
    from sage.all import matrix, GF
    F2 = GF(2)
    na = len(M.arrows)
    K = matrix(F2, len(cons), na, sparse=False)
    for i, vs in enumerate(cons):
        for v in vs:
            K[i, v] += 1
    kerK = K.right_kernel_matrix()
    Mb = matrix(F2, M.nb, na, sparse=False)
    for j, (T, V, U, U0) in enumerate(M.bits):
        for a in (A[(T, U)], A[(U, V)], A[(T, U0)], A[(U0, V)]):
            Mb[j, a] += 1
    Img = Mb * kerK.transpose()
    print("%s: known at the start %d (forced %d); G_0 dim %d; image on the %d bits: dim %d" % (
        case, len(D), sum(1 for T in D if M.dimD[T] in (0, len(M.N[T]))), kerK.nrows(), M.nb, Img.rank()))


if __name__ == "__main__":
    main()
