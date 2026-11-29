"""
18 -- independent existence test for L2 (division homotopy) and L3 (dot lemma), complete homogeneous ansatz.

  div Y :  d_L H + H d_L = Q - R F      on C_L  (R = the division edge of 18 Thm. 2.8, F = tree formula)
  div X :  d_R H + H d_R = Q - F R      on C_R
  negative control: right-hand side 2Q - RF (resp. 2Q - FR)  (RF ~ 2Q would mean Q ~ 0)
Q = floor(P / zeta zeta')_{x_m}, labelled at each vertex.  H ranges over ALL homogeneous elements of the degree
(06_lib.ChainMapSystem: every klrw braid x every monomial), so solvability is a statement about the Hom complex.

    sage -python 18_l2check.py TYPE RANK RED WORD [Y|X|both]
"""
import os, sys, time, importlib
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
L18 = importlib.import_module("18_lib")
L6 = importlib.import_module("06_lib")
EX = importlib.import_module("18_l2explore")
log = L18.log


def build_R(O, z):
    k = O.k(z)
    rows = {}
    for I in O.CL():
        num = O.add(O.Psi(I), O.compose(O.dL, k, I), O.compose(k, O.dR, I), coeffs=[1, -1, 1])
        q, nb = L18.divide_row(num, O.zetap(I))
        assert nb == 0
        rows[I] = q
    return lambda I: rows[I]


def Qrow(O, I):
    S, m = O.S, O.m
    (a,) = O.same
    xm, xa = O.xdot(I, m), O.xdot(I, a)
    lab = S.labels(I)
    P = S.D.one()
    for y in list(range(1, m)) + ["W"]:
        P *= L6.qfactor(S, lab, m, y)
    Q, rho = EX.divide_in(P, xm, -(xm - xa) ** 2)
    return Q


def solve(O, side, factor=1):
    S = O.S
    (a,) = O.same
    z = [y for y in O.linkers() if O.is_free(y)][0]
    R = build_R(O, z)
    if side == "Y":
        verts = O.CL()
        dd = O.dL
        comp = lambda I: O.compose(R, O.F, I)
    else:
        verts = O.CR()
        dd = O.dR
        comp = lambda I: O.compose(O.F, R, I)
    rhs = {}
    s = None
    for I in verts:
        row = comp(I)
        Qe = factor * Qrow(O, I) * S.eI(I)
        diag = Qe - row.get(I, S.KLRW.zero())
        if not diag.is_zero():
            rhs[(I, I)] = diag
        for K, el in row.items():
            if K != I:
                rhs[(I, K)] = -el
        if s is None and not Qe.is_zero():
            s = Qe.degree(check_if_homogeneous=True)
    vset = set(verts)
    dA = lambda I: {K: v for K, v in dd(I).items() if K in vset}
    sysm = L6.ChainMapSystem(S, dA, dA, S.deg, S.deg, hdeg=1, sgn=-1, shift=s, verts=verts)
    A = sysm.matrix()
    b = sysm.rhs_vector(rhs)
    n_rows = len(sysm.rows)
    if b.degree() != A.nrows():
        # rows introduced by the rhs only
        from sage.matrix.constructor import matrix
        from sage.rings.rational_field import QQ
        A = sysm.matrix()
        b = sysm.rhs_vector(rhs)
    A = sysm.matrix()
    try:
        A.solve_right(b)
        ok = True
    except ValueError:
        ok = False
    return ok, len(sysm.vars), len(sysm.rows)


def main(ct, red, word, sides):
    t0 = time.time()
    O = L18.Stack(ct, red, word)
    out = []
    for side in sides:
        ok, nv, nr = solve(O, side)
        neg, _, _ = solve(O, side, factor=2)
        out.append("%s: solvable=%s (unknowns %d, rows %d), negctrl(2Q) solvable=%s" % (side, ok, nv, nr, neg))
    log("  %s red %d (prefix pairs %s): %s [%.0fs]" % ("".join(map(str, word)), red, O.ppairs, " | ".join(out), time.time() - t0))


if __name__ == "__main__":
    sides = {"Y": ["Y"], "X": ["X"], "both": ["Y", "X"]}[sys.argv[5] if len(sys.argv) > 5 else "both"]
    main([sys.argv[1], int(sys.argv[2])], int(sys.argv[3]), [int(ch) for ch in sys.argv[4]], sides)
