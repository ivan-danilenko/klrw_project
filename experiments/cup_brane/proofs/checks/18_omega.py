"""
18 (round 2) -- the 2-cell numerator omega = h A + B h for Koszul homotopies (18 section 4, Prop. 4.4):
for a word u = u'.n (twin a of n) and a slot j of u', A = iota_L(Y_j) on C_L, B = iota_R(Y_j) on C_R
(the element of Y_j transported WITHOUT sign change, as in 16_dotrec.Ksub), h = 11's transport row (14_onestack):
check  h A + B h == 0  at every source of C_R (expected when u' is multiplicity-free), and report the opposite sign.
Also: X_m := (x_m on C_L and C_R) + s*h (C_R -> C_L) is a chain endomorphism of C(u) for s = +1 or -1 (reports which).

    sage -python 18_omega.py TYPE RANK RED WORD
"""
import os, sys, importlib
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
O14 = importlib.import_module("14_onestack")
L18 = importlib.import_module("18_lib")
L6 = importlib.import_module("06_lib")
log = L18.log


def main(ct, red, word):
    O = O14.OneStack(ct, red, word)
    Q = L18.Stack(ct, red, word)
    S, m = O.S, O.m
    (a,) = O.same
    z = S.KLRW.zero()
    res = []
    for j in range(1, m):
        def A(I, j=j):
            return Q.Y(j, "L")(I) if m not in I else {}
        def Bm(I, j=j):
            if m not in I:
                return {}
            return {K: -v for K, v in Q.Y(j, "R")(I).items()}       # element of Y_j(I - m), no sign change
        bad_plus = bad_minus = 0
        for I in O.CR():
            hA = Q.compose(O.h, A, I)
            Bh = Q.compose(Bm, O.h, I)
            if Q.add(hA, Bh):
                bad_plus += 1
            if Q.add(hA, Bh, coeffs=[1, -1]):
                bad_minus += 1
        res.append("j=%d: hA+Bh!=0 at %d, hA-Bh!=0 at %d" % (j, bad_plus, bad_minus))
    # X_m chain endomorphism
    out = []
    for s in (1, -1):
        def Xm(I, s=s):
            row = {I: Q.xdot(I, m) * S.eI(I)}
            if m in I:
                for K, v in O.h(I).items():
                    row[K] = row.get(K, z) + s * v
            return row
        bad = 0
        for I in L6.subsets(m):
            lhs = Q.add(Q.compose(S.d, Xm, I), Q.compose(Xm, S.d, I), coeffs=[1, -1])
            if lhs:
                bad += 1
        out.append("s=%+d: [d, X_m] != 0 at %d sources" % (s, bad))
    log("  %s red %d (a=%d): %s | X_m: %s" % ("".join(map(str, word)), red, a, "; ".join(res), "; ".join(out)))


if __name__ == "__main__":
    main([sys.argv[1], int(sys.argv[2])], int(sys.argv[3]), [int(ch) for ch in sys.argv[4]])
