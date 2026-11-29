"""
18 round 3 -- the Taylor homotopy.  For a family T on C_L with coefficients in the klrw basis (dots at the source), let
J(T) := T|_{x_m = x_a} + (x_m - x_a) * (dT/dx_m)|_{x_m = x_a}   (first-order Taylor truncation in x_m at x_a),
W := zeta' R h + k Phi,  H_J := (W - J(W)) / (zeta zeta')   (always polynomial).
Test:  R F + [d_L, H_J] = Q  on C_L  (Div with H_div = H_J), and the X side analogue on C_R:
W^X := Phi k - zeta' h R (C_R -> C_R), H^X_J := (W^X - J(W^X)) / (zeta zeta'),  F R + [d_R, H^X_J] = Q;
and Z = F H_J + H^X_J F == e h.  Negative control: zeroth-order truncation J0(T) = T|_{x_m=x_a}.
    sage -python 18_taylor.py TYPE RANK RED WORD
"""
import os, sys, time, importlib
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
L18 = importlib.import_module("18_lib")
L6 = importlib.import_module("06_lib")
CHK = importlib.import_module("18_l2check")
O14 = importlib.import_module("14_onestack")
log = L18.log


def trunc(row, xm, xa, order=1):
    out = {}
    for K, el in row.items():
        par = el.parent()
        acc = par.zero()
        for b, f in el:
            g = f.subs({xm: xa})
            if order >= 1:
                g += (xm - xa) * f.derivative(xm).subs({xm: xa})
            if not g.is_zero():
                acc += par.term(b, g)
        if not acc.is_zero():
            out[K] = acc
    return out


def main(ct, red, word, order=1):
    t0 = time.time()
    O = L18.Stack(ct, red, word)
    O1 = O14.OneStack(ct, red, word)
    S, m = O.S, O.m
    (a,) = O.same
    z = [y for y in O.linkers() if O.is_free(y)][0]
    R = CHK.build_R(O, z)
    kk = O.k(z)
    Phi = lambda I: {I - {m}: L6.Dlab(S, S.labels(I), S.labels(I - {m}))}
    h = O1.h
    HY, HX = {}, {}
    for I in O.CL():
        xm, xa = O.xdot(I, m), O.xdot(I, a)
        W = O.add(O.scal(xm - xa, O.compose(R, h, I)), O.compose(kk, Phi, I), O.scal(xm - xa, O.compose(kk, O.F, I)), coeffs=[1, 1, -2])
        D = O.add(W, trunc(W, xm, xa, order), coeffs=[1, -1])
        q, nb = L18.divide_row(D, -(xm - xa) ** 2)
        assert nb == 0
        HY[I] = q
    for I in O.CR():
        xm, xa = O.xdot(I, m), O.xdot(I, a)
        W = O.add(O.compose(Phi, kk, I), O.scal(xm - xa, O.compose(h, R, I)), coeffs=[1, -1])
        D = O.add(W, trunc(W, xm, xa, order), coeffs=[1, -1])
        q, nb = L18.divide_row(D, -(xm - xa) ** 2)
        assert nb == 0
        HX[I] = q
    fY, fX = (lambda I: HY[I]), (lambda I: HX[I])
    badY = badX = badZ = 0
    for I in O.CL():
        lhs = O.add(O.compose(R, O.F, I), O.compose(O.dL, fY, I), O.compose(fY, O.dL, I))
        if O.add(lhs, {I: CHK.Qrow(O, I) * S.eI(I)}, coeffs=[1, -1]):
            badY += 1
    for I in O.CR():
        lhs = O.add(O.compose(O.F, R, I), O.compose(O.dR, fX, I), O.compose(fX, O.dR, I))
        if O.add(lhs, {I: CHK.Qrow(O, I) * S.eI(I)}, coeffs=[1, -1]):
            badX += 1
        Z = O.add(O.compose(O.F, fY, I), O.compose(fX, O.F, I))
        xm, xa = O.xdot(I, m), O.xdot(I, a)
        Qd = CHK.Qrow(O, I)
        e = Qd.derivative(xm)
        if O.add(Z, O.scal(e, h(I)), coeffs=[1, -1]):
            badZ += 1
    log("  %s red %d (order %d): Div_Y fails at %d/%d, Div_X fails at %d/%d, Z = e h fails at %d/%d [%.0fs]"
        % ("".join(map(str, word)), red, order, badY, len(O.CL()), badX, len(O.CR()), badZ, len(O.CR()), time.time() - t0))


if __name__ == "__main__":
    ct = [sys.argv[1], int(sys.argv[2])]
    main(ct, int(sys.argv[3]), [int(ch) for ch in sys.argv[4]], 1)
    if len(sys.argv) > 5 and sys.argv[5] == "neg":
        main(ct, int(sys.argv[3]), [int(ch) for ch in sys.argv[4]], 0)
