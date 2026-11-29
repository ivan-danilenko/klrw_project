"""
18 round 3 -- the sign twist R^flat := zeta^{-1} R zeta (hand-over terms of R, bijection (a m), change sign).
Tests Prop. 3.1:  zeta zeta' X F == P - [d_L, zeta' R h + k Phi]  for X = R and X = R^flat, and whether R^flat == R.
    sage -python 18_flat.py TYPE RANK RED WORD
"""
import os, sys, importlib
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
L18 = importlib.import_module("18_lib")
L6 = importlib.import_module("06_lib")
CHK = importlib.import_module("18_l2check")
EX = importlib.import_module("18_l2explore")
O14 = importlib.import_module("14_onestack")
log = L18.log


def flat(O, row, I):
    """sign of every term whose bijection sends slot m to slot a flipped"""
    S, m = O.S, O.m
    (a,) = O.same
    out = {}
    for K, el in row.items():
        par = el.parent()
        acc = par.zero()
        for (b, f), (sigma, wd, cf) in zip(list(el), L6.terms_of(S, I, K, el)):
            s = -1 if sigma[m - 1] == a else 1
            acc += s * par.term(b, f)
        if not acc.is_zero():
            out[K] = acc
    return out


def main(ct, red, word):
    O = L18.Stack(ct, red, word)
    O1 = O14.OneStack(ct, red, word)
    S, m = O.S, O.m
    (a,) = O.same
    z = [y for y in O.linkers() if O.is_free(y)][0]
    R = CHK.build_R(O, z)
    Rf = lambda I: flat(O, R(I), I)
    kk = O.k(z)
    Phi = lambda I: {I - {m}: L6.Dlab(S, S.labels(I), S.labels(I - {m}))}
    h = O1.h
    same = sum(1 for I in O.CL() if O.add(R(I), Rf(I), coeffs=[1, -1]))
    W = lambda I: O.add(O.scal(O.xdot(I, m) - O.xdot(I, a), O.compose(R, h, I)), O.compose(kk, Phi, I))
    bad = {"R": 0, "Rflat": 0}
    for I in O.CL():
        xm, xa = O.xdot(I, m), O.xdot(I, a)
        P = EX.bigon_P(type("ns", (), {"S": S, "O": O, "m": m})(), I)
        rhs = O.add({I: P * S.eI(I)}, O.compose(O.dL, W, I), O.compose(W, O.dL, I), coeffs=[1, -1, -1])
        for nm, X in (("R", R), ("Rflat", Rf)):
            lhs = O.scal(-(xm - xa) ** 2, O.compose(X, O.F, I))
            if O.add(lhs, rhs, coeffs=[1, -1]):
                bad[nm] += 1
    # (Div) for R^flat (complete ansatz is in 18_l2check for R)
    log("  %s red %d: R^flat != R at %d/%d sources; Prop. 3.1 identity fails with R at %d, with R^flat at %d"
        % ("".join(map(str, word)), red, same, len(O.CL()), bad["R"], bad["Rflat"]))


if __name__ == "__main__":
    main([sys.argv[1], int(sys.argv[2])], int(sys.argv[3]), [int(ch) for ch in sys.argv[4]])


def corrected(ct, red, word):
    """Prop. 3.1 (corrected):  zeta zeta' R F == P - [d_L, W#],  W# = zeta' R h + k Phi - 2 zeta' k F  (tree world);
    negative control: the round-1 W = zeta' R h + k Phi."""
    O = L18.Stack(ct, red, word)
    O1 = O14.OneStack(ct, red, word)
    S, m = O.S, O.m
    (a,) = O.same
    z = [y for y in O.linkers() if O.is_free(y)][0]
    R = CHK.build_R(O, z)
    kk = O.k(z)
    Phi = lambda I: {I - {m}: L6.Dlab(S, S.labels(I), S.labels(I - {m}))}
    h = O1.h
    res = []
    for nm, c in (("W#", -2), ("W(round 1)", 0)):
        W = lambda I, c=c: O.add(O.scal(O.xdot(I, m) - O.xdot(I, a), O.compose(R, h, I)), O.compose(kk, Phi, I),
                                 O.scal(O.xdot(I, m) - O.xdot(I, a), O.compose(kk, O.F, I)), coeffs=[1, 1, c])
        bad = 0
        for I in O.CL():
            xm, xa = O.xdot(I, m), O.xdot(I, a)
            P = EX.bigon_P(type("ns", (), {"S": S, "O": O, "m": m})(), I)
            rhs = O.add({I: P * S.eI(I)}, O.compose(O.dL, W, I), O.compose(W, O.dL, I), coeffs=[1, -1, -1])
            lhs = O.scal(-(xm - xa) ** 2, O.compose(R, O.F, I))
            bad += bool(O.add(lhs, rhs, coeffs=[1, -1]))
        res.append("%s: fails at %d/%d" % (nm, bad, len(O.CL())))
    log("  CORR %s red %d: %s" % ("".join(map(str, word)), red, "; ".join(res)))


if __name__ == "__main__" and len(sys.argv) > 5 and sys.argv[5] == "corr":
    corrected([sys.argv[1], int(sys.argv[2])], int(sys.argv[3]), [int(ch) for ch in sys.argv[4]])
