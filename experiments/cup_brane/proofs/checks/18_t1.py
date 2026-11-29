"""
18 -- (T1): the G'-conjugate of a labelled dot of a prefix-pair strand.
For a prefix pair p = (y, b):  X_b := x_b + eps * r_p * [sigma_p]  (on vertices y not in I, b in I; eps = sign of G' term)
X_y := x_y - eps * r_p * [sigma_p];  check  G' X_s == x_s G'  (first-then, on C_L: x_s then G' vs G' then X_s) exactly.
    sage -python 18_t1.py TYPE RANK RED WORD
"""
import os, sys, importlib
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
L18 = importlib.import_module("18_lib")
L6 = importlib.import_module("06_lib")
log = L18.log


def main(ct, red, word):
    O = L18.Stack(ct, red, word)
    S, m = O.S, O.m
    verts = O.CL()
    res = []
    for (y, b) in O.ppairs:
        for s, sgn in ((b, 1), (y, -1)):
            def X(I, s=s, sgn=sgn):
                out = {I: O.xdot(I, s) * S.eI(I)}
                if y not in I and b in I:
                    J = (I - {b}) | {y}
                    sig = list(range(1, m + 1)); sig[y - 1], sig[b - 1] = b, y
                    eps = L6.perm_sign([y if x == b else x for x in sorted(I)])
                    out[J] = sgn * eps * S.r(S.col(b)) * S.term_element(I, J, tuple(sig))
                return out
            xs = lambda I, s=s: {I: O.xdot(I, s) * S.eI(I)}
            bad = sum(1 for I in verts if O.add(O.compose(xs, O.Gp, I), O.compose(O.Gp, X, I), coeffs=[1, -1]))
            res.append(((y, b), s, bad))
    log("  %s red %d pairs %s : %s" % ("".join(map(str, word)), red, O.ppairs, res))


if __name__ == "__main__":
    main([sys.argv[1], int(sys.argv[2])], int(sys.argv[3]), [int(ch) for ch in sys.argv[4]])
