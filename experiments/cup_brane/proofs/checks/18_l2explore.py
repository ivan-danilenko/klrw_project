"""
18 -- exploration for L2 in the intertwiner prefix world (discovery script; the checks are in 18_l2.py).

    sage -python 18_l2explore.py TYPE RANK RED WORD
"""
import os, sys, importlib
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
L18 = importlib.import_module("18_lib")
L6 = importlib.import_module("06_lib")
log = L18.log


def main(ct, red, word):
    O = L18.Stack(ct, red, word)
    S, m, c = O.S, O.m, O.c
    (a,) = O.same
    free = [z for z in O.linkers() if O.is_free(z)]
    z = free[0]
    zp = [y for y in O.linkers() if y != z][0]
    rc = S.r(c)
    log("word", word, "a", a, "z", z, "z'", zp)
    CL, CR = O.CL(), O.CR()
    k = O.k(z)
    # R_Phi
    Rrows = {}
    for I in CL:
        num = O.add(O.Psi(I), O.compose(O.dPhiL, k, I), O.compose(k, O.dPhiR, I), coeffs=[1, -1, 1])
        q, nb = L18.divide_row(num, O.zetap(I))
        assert nb == 0
        Rrows[I] = q
    RPhi = lambda I: Rrows[I]
    # h_Phi with both signs; F_Phi
    sig = O.sigma_am()

    def hPhi_s(s):
        def f(I):
            if a in I:
                return {}
            K = (I - {m}) | {a}
            eps = L6.perm_sign([a if x == m else x for x in sorted(I)])
            return {K: s * eps * (-rc) * O.bracket(I, K, sig)}
        return f

    Phi = lambda I: {I - {m}: L6.Dlab(S, S.labels(I), S.labels(I - {m}))}
    for s in (1, -1):
        hP = hPhi_s(s)
        bad = 0
        for I in CR:
            num = O.add(Phi(I), O.compose(hP, O.dPhiL, I), O.compose(O.dPhiR, hP, I), coeffs=[1, -1, 1])
            zeta = O.xdot(I, a) - O.xdot(I, m)
            q, nb = L18.divide_row(num, zeta)
            bad += nb > 0
        log("  h_Phi sign", s, ": non-divisible sources", bad)


if __name__ == "__main__":
    main([sys.argv[1], int(sys.argv[2])], int(sys.argv[3]), [int(ch) for ch in sys.argv[4]])


def setup(ct, red, word):
    """returns a namespace with the Phi-world objects of L2."""
    import types
    O = L18.Stack(ct, red, word)
    S, m, c = O.S, O.m, O.c
    (a,) = O.same
    free = [z for z in O.linkers() if O.is_free(z)]
    z = free[0]
    zp = [y for y in O.linkers() if y != z][0]
    rc = S.r(c)
    CL, CR = O.CL(), O.CR()
    k = O.k(z)
    sig = O.sigma_am()
    ns = types.SimpleNamespace(O=O, S=S, m=m, c=c, a=a, z=z, zp=zp, rc=rc, CL=CL, CR=CR, k=k)
    Rrows = {}
    for I in CL:
        num = O.add(O.Psi(I), O.compose(O.dPhiL, k, I), O.compose(k, O.dPhiR, I), coeffs=[1, -1, 1])
        q, nb = L18.divide_row(num, O.zetap(I))
        assert nb == 0
        Rrows[I] = q
    ns.R = lambda I: Rrows[I]

    def hP(I):
        if a in I:
            return {}
        K = (I - {m}) | {a}
        eps = L6.perm_sign([a if x == m else x for x in sorted(I)])
        return {K: eps * (-rc) * O.bracket(I, K, sig)}
    ns.h = hP
    ns.Phi = lambda I: {I - {m}: L6.Dlab(S, S.labels(I), S.labels(I - {m}))}
    Frows = {}
    for I in CR:
        num = O.add(ns.Phi(I), O.compose(hP, O.dPhiL, I), O.compose(O.dPhiR, hP, I), coeffs=[1, -1, 1])
        zeta = O.xdot(I, a) - O.xdot(I, m)
        q, nb = L18.divide_row(num, zeta)
        assert nb == 0
        Frows[I] = q
    ns.F = lambda I: Frows[I]
    return ns


def bigon_P(ns, I):
    S, O = ns.S, ns.O
    lab = S.labels(I)
    out = S.D.one()
    for y in list(range(1, ns.m)) + ["W"]:
        out *= L6.qfactor(S, lab, ns.m, y)
    return out


def divide_in(f, x, g):
    """Euclidean division of the polynomial f by g (monic up to sign in the variable x)."""
    R = f.parent()
    fx = f.polynomial(x)
    gx = g.polynomial(x)
    lc = gx.leading_coefficient()
    assert lc in (1, -1)
    q, r = (fx * lc).quo_rem(gx * lc)
    # f = q * g + r  (q computed with g*lc monic ... careful)
    q, r = fx.quo_rem(gx * lc)
    q = q * lc
    return R(q), R(r)


def explore(ct, red, word):
    ns = setup(ct, red, word)
    O, S, a, m, z, zp, rc = ns.O, ns.S, ns.a, ns.m, ns.z, ns.zp, ns.rc
    bad_div, bad_E1 = 0, 0
    report = []
    for I in ns.CL:
        xm, xa = O.xdot(I, m), O.xdot(I, a)
        P = bigon_P(ns, I)
        zz = -(xm - xa) ** 2
        Q, rho = divide_in(P, xm, zz)
        Q1, rho1 = divide_in(P, xm, xm - xa)
        lab = S.labels(I)
        Pa = O.Pz(a, I)                         # inner bigon of a
        qazp = L6.qfactor(S, lab, a, zp)
        E1 = O.scal(rc ** 2 * Pa * qazp, O.Y(z, "L")(I))
        kPhi = O.compose(ns.k, ns.Phi, I)
        diff = O.add(kPhi, E1, coeffs=[1, -1])
        if not L18.is_zero_mod(diff, xm - xa):
            bad_E1 += 1
        # RF - Q
        RF = O.compose(ns.R, ns.F, I)
        report.append((I, RF, Q))
    log("word", word, "E' == kPhi mod zeta' failures:", bad_E1)
    return ns, report


if __name__ == "__main__" and len(sys.argv) > 5 and sys.argv[5] == "explore":
    explore([sys.argv[1], int(sys.argv[2])], int(sys.argv[3]), [int(ch) for ch in sys.argv[4]])


def reduce_mod(row, xm, xa):
    """substitute x_m := x_a in every coefficient (dots at the source)."""
    out = {}
    for K, el in row.items():
        par = el.parent()
        acc = par.zero()
        for b, f in el:
            g = f.subs({xm: xa})
            if not g.is_zero():
                acc += par.term(b, g)
        if not acc.is_zero():
            out[K] = acc
    return out


def show_M(ct, red, word):
    ns = setup(ct, red, word)
    O, S, a, m, z, zp, rc = ns.O, ns.S, ns.a, ns.m, ns.z, ns.zp, ns.rc
    H1 = {}
    for I in ns.CL:
        xm, xa = O.xdot(I, m), O.xdot(I, a)
        lab = S.labels(I)
        Pa = O.Pz(a, I)
        qazp = L6.qfactor(S, lab, a, zp)
        E1 = O.scal(rc ** 2 * Pa * qazp, O.Y(z, "L")(I))
        diff = O.add(O.compose(ns.k, ns.Phi, I), E1, coeffs=[1, -1])
        q, nb = L18.divide_row(diff, xm - xa)
        assert nb == 0
        H1[I] = q
    for I in ns.CL:
        xm, xa = O.xdot(I, m), O.xdot(I, a)
        M = O.add(H1[I], O.compose(ns.R, ns.h, I))
        Mr = reduce_mod(M, xm, xa)
        for K, el in Mr.items():
            for sigma, wd, coeff in L6.terms_of(S, I, K, el):
                log("  %8s -> %-8s %-10s %s" % (L6.fmt_set(I), L6.fmt_set(K), L6.cycles_str(sigma), coeff.factor()))
    return ns, H1


if __name__ == "__main__" and len(sys.argv) > 5 and sys.argv[5] == "M":
    show_M([sys.argv[1], int(sys.argv[2])], int(sys.argv[3]), [int(ch) for ch in sys.argv[4]])


def show_M2(ct, red, word):
    """corrected second-division datum: zeta R F = Q' - [d_L, M],  M = H'_1 + R h - 2 k F  (intertwiner prefix world)."""
    ns = setup(ct, red, word)
    O, S, a, m, z, zp, rc = ns.O, ns.S, ns.a, ns.m, ns.z, ns.zp, ns.rc
    H1, Mrows = {}, {}
    for I in ns.CL:
        xm, xa = O.xdot(I, m), O.xdot(I, a)
        lab = S.labels(I)
        E1 = O.scal(rc ** 2 * O.Pz(a, I) * L6.qfactor(S, lab, a, zp), O.Y(z, "L")(I))
        q, nb = L18.divide_row(O.add(O.compose(ns.k, ns.Phi, I), E1, coeffs=[1, -1]), xm - xa)
        assert nb == 0
        H1[I] = q
    for I in ns.CL:
        Mrows[I] = O.add(H1[I], O.compose(ns.R, ns.h, I), O.compose(ns.k, ns.F, I), coeffs=[1, 1, -2])
    # check zeta R F = Q' - [d, M]
    bad = 0
    for I in ns.CL:
        xm, xa = O.xdot(I, m), O.xdot(I, a)
        Q1, _ = divide_in(bigon_P(ns, I), xm, xm - xa)
        lhs = O.scal(xa - xm, O.compose(ns.R, ns.F, I))
        Mf = lambda J: Mrows[J]
        rhs = O.add({I: Q1 * S.eI(I)}, O.compose(O.dPhiL, Mf, I), O.compose(Mf, O.dPhiL, I), coeffs=[1, -1, -1])
        bad += bool(O.add(lhs, rhs, coeffs=[1, -1]))
    log("  identity zeta R F = Q' - [d, M] fails at", bad, "sources")
    nonid = 0
    for I in ns.CL:
        xm, xa = O.xdot(I, m), O.xdot(I, a)
        Mr = reduce_mod(Mrows[I], xm, xa)
        for K, el in Mr.items():
            for sigma, wd, coeff in L6.terms_of(S, I, K, el):
                if sigma[m - 1] == a:
                    nonid += 1
                log("  %8s -> %-8s %-10s %s" % (L6.fmt_set(I), L6.fmt_set(K), L6.cycles_str(sigma), coeff.factor()))
    log("  exchange terms of M mod zeta:", nonid)
    return ns


if __name__ == "__main__" and len(sys.argv) > 5 and sys.argv[5] == "M2":
    show_M2([sys.argv[1], int(sys.argv[2])], int(sys.argv[3]), [int(ch) for ch in sys.argv[4]])
