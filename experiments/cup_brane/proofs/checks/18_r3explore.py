"""
18 round 3 -- discovery: the null-homotopy E of rho on C_L hidden in (Div) (Cor. 3.2), for a word whose prefix is
multiplicity-free except the twin:  E_true := W - zeta zeta' H_div,  W = zeta' R h + k Phi,  H_div = 16's Rule D.
Compares with the Koszul null-homotopy E_K = A_a Y_a + A_z Y_z of rho, and tests whether the (a m)-bijection part of W is
divisible by zeta zeta' (it must be if E has no (a m) terms).
    sage -python 18_r3explore.py TYPE RANK RED WORD
"""
import os, sys, importlib
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
T = importlib.import_module("16_lib")
RU = importlib.import_module("16_rules")
L6 = importlib.import_module("06_lib")
L18 = importlib.import_module("18_lib")
log = L18.log


def main(ct, red, word):
    O = T.onestack(ct, red, word)
    Q18 = L18.Stack(ct, red, word)
    S, m = O.S, O.m
    WY = RU.OneTwin(ct, red, word)
    a, z, zp = WY.a, WY.z, WY.zp
    rc = S.r(O.c)
    kk = Q18.k(z)
    Phi = lambda I: {I - {m}: L6.Dlab(S, S.labels(I), S.labels(I - {m}))}
    zero = O.zero
    sig_am = Q18.sigma_am()
    n_nondiv, n_terms = 0, 0
    shapes = {}
    for I in O.CL():
        xm, xa = Q18.xdot(I, m), Q18.xdot(I, a)
        zz = -(xm - xa) ** 2
        W = T.addrows(T.scal_row(xm - xa, T.compose(WY.R, O.h, I, zero)), Q18.compose(kk, Phi, I),
                      T.scal_row(xm - xa, Q18.compose(kk, O.F, I)), coeffs=[1, 1, -2])
        Hd = WY.Hdiv(I)
        Et = T.addrows(W, {K: zz * v for K, v in Hd.items()}, coeffs=[1, -1])
        for K, el in Et.items():
            for sigma, wd, coeff in L6.terms_of(S, I, K, el):
                key = (L6.cycles_str(sigma), len(K) - len(I))
                shapes[key] = shapes.get(key, 0) + 1
        for K, el in W.items():
            for sigma, wd, coeff in L6.terms_of(S, I, K, el):
                if sigma[m - 1] == a:
                    n_terms += 1
                    if not (coeff.quo_rem(zz)[1]).is_zero():
                        n_nondiv += 1
    log("  %s red %d (a=%d z=%d z'=%d): (a m)-terms of W: %d, not divisible by zeta zeta': %d ; shapes of E_true: %s"
        % ("".join(map(str, word)), red, a, z, zp, n_terms, n_nondiv, sorted(shapes.items())))


if __name__ == "__main__":
    main([sys.argv[1], int(sys.argv[2])], int(sys.argv[3]), [int(ch) for ch in sys.argv[4]])


def show(ct, red, word):
    O = T.onestack(ct, red, word)
    Q18 = L18.Stack(ct, red, word)
    S, m = O.S, O.m
    WY = RU.OneTwin(ct, red, word)
    a, z = WY.a, WY.z
    kk = Q18.k(z)
    Phi = lambda I: {I - {m}: L6.Dlab(S, S.labels(I), S.labels(I - {m}))}
    zero = O.zero
    for I in O.CL():
        xm, xa = Q18.xdot(I, m), Q18.xdot(I, a)
        zz = -(xm - xa) ** 2
        RH = T.scal_row(xm - xa, T.compose(WY.R, O.h, I, zero))
        KP = Q18.compose(kk, Phi, I)
        Hd = WY.Hdiv(I)
        Et = T.addrows(RH, KP, {K: zz * v for K, v in Hd.items()}, coeffs=[1, 1, -1])
        for nm, row in (("E", Et), ("kPhi", KP), ("z'Rh", RH)):
            for K, el in row.items():
                for sigma, wd, coeff in L6.terms_of(S, I, K, el):
                    if sigma[m - 1] == a:
                        log("  %-5s %6s -> %-8s %-8s %s" % (nm, L6.fmt_set(I), L6.fmt_set(K), L6.cycles_str(sigma), coeff.factor()))


if __name__ == "__main__" and len(sys.argv) > 5 and sys.argv[5] == "show":
    show([sys.argv[1], int(sys.argv[2])], int(sys.argv[3]), [int(ch) for ch in sys.argv[4]])


def show_id(ct, red, word):
    TY = importlib.import_module("18_taylor")
    O = T.onestack(ct, red, word)
    Q18 = L18.Stack(ct, red, word)
    S, m = O.S, O.m
    WY = RU.OneTwin(ct, red, word)
    a, z = WY.a, WY.z
    kk = Q18.k(z)
    Phi = lambda I: {I - {m}: L6.Dlab(S, S.labels(I), S.labels(I - {m}))}
    zero = O.zero
    for I in O.CL():
        xm, xa = Q18.xdot(I, m), Q18.xdot(I, a)
        zz = -(xm - xa) ** 2
        W = T.addrows(T.scal_row(xm - xa, T.compose(WY.R, O.h, I, zero)), Q18.compose(kk, Phi, I))
        Et = T.addrows(W, {K: zz * v for K, v in WY.Hdiv(I).items()}, coeffs=[1, -1])
        JW = TY.trunc(W, xm, xa, 1)
        dif = T.addrows(Et, JW, coeffs=[1, -1])
        for K, el in dif.items():
            for sigma, wd, coeff in L6.terms_of(S, I, K, el):
                log("  E-J(W) %6s -> %-8s %-8s %s" % (L6.fmt_set(I), L6.fmt_set(K), L6.cycles_str(sigma), coeff.factor()))


if __name__ == "__main__" and len(sys.argv) > 5 and sys.argv[5] == "id":
    show_id([sys.argv[1], int(sys.argv[2])], int(sys.argv[3]), [int(ch) for ch in sys.argv[4]])
