"""
R18: Props. 3.1 (corrected and round-1 forms), 3.3, 3.4 of 18 on new words.

  3.1  zeta zeta' R F = P - [d_L, W#],  W# = zeta' R h + k Phi - 2 zeta' k F      (tree world, h with (star))
       round-1 form  W1 = zeta' R h + k Phi  (should fail);  also W# = Psi h + zeta k F + (k h d_L - d_L k h)
  3.3  E' = r_c^2 P_a q_{a z'} (1 x Y_z):  [d_PhiL, E'] = rho' = P|_{x_m = x_a},  E' = k Phi mod zeta',
       R_Phi Phi = Q' - [d_PhiL, (k Phi - E')/zeta']   (intertwiner world; Q' = floor(P/zeta')_{x_m})
       control: E' built with z and z' exchanged
  3.4  h_Phi = -r_c eps_a(I - m) [(a m)] :  Phi - h_Phi d_PhiL + d_PhiR h_Phi in zeta A, quotient F_Phi a chain map;
       control: opposite sign of h_Phi

    sage -python R18_prop3.py TYPE RANK RED WORD [WORD ...]
"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from R18_lib import One, log, fs, parse_word, L6  # noqa


def Pinner(O, I, z):
    lab = O.lab(I)
    p = O.D.one()
    for y in list(range(1, z)) + ["W"]:
        p *= L6.qfactor(O.S, lab, z, y)
    return p


def run(t, n, red, word):
    O = One([t, n], red, word)
    S, m, a = O.S, O.m, O.a
    w = "".join(map(str, word))
    lk = O.linkers()
    free = [z for z in lk if O.is_free(z)]
    z = free[0]
    zp = [y for y in lk if y != z]
    log("%s red %d: a=%d, linkers %s, free %s, prefix pairs %s" % (w, red, a, lk, free, O.ppairs))
    k = O.kmap(z)
    # ---------------- Prop 3.1, tree world
    h = O.h_F1() if not O.ppairs else O.h_H()
    st = O.star_defect(h)
    R, nd = O.edge(z)
    Rf = lambda I: R.get(frozenset(I), {})
    bad31 = bad31_r1 = bad31_alt = 0
    for I in O.CL:
        zz = O.zeta(I) * O.zetap(I)
        lhs = {K: zz * el for K, el in O.mul(Rf, O.F, I).items()}
        P = {frozenset(I): O.P(I) * S.eI(I)}

        def Wsharp(I, form):
            parts = [(1, {K: O.zetap(I) * el for K, el in O.mul(Rf, h, I).items()}),
                     (1, O.mul(k, O.Phi, I))]
            if form == "corr":
                parts.append((-2, {K: O.zetap(I) * el for K, el in O.mul(k, O.F, I).items()}))
            return O.add(*parts)

        for form in ("corr", "r1"):
            Wf = lambda J, form=form: Wsharp(J, form)
            br = O.add((1, O.mul(O.dL, Wf, I)), (1, O.mul(Wf, O.dL, I)))
            row = O.add((1, lhs), (-1, P), (1, br))
            if row:
                if form == "corr":
                    bad31 += 1
                else:
                    bad31_r1 += 1
        # alternative expression of W#
        alt = O.add((1, O.mul(O.Psi, h, I)), (1, {K: O.zeta(I) * el for K, el in O.mul(k, O.F, I).items()}),
                    (1, O.mul(lambda J: O.mul(k, h, J), O.dL, I)), (-1, O.mul(O.dL, lambda J: O.mul(k, h, J), I)))
        bad31_alt += bool(O.add((1, alt), (-1, Wsharp(I, "corr"))))
    log("   3.1: (star) fails %d; corrected identity fails at %d/%d; round-1 form fails at %d/%d; "
        "W# = Psi h + zeta k F + (khd_L - d_Lkh) fails at %d" % (len(st), bad31, len(O.CL), bad31_r1, len(O.CL), bad31_alt))
    # ---------------- Prop 3.3, intertwiner world
    if len(zp) == 1:
        def Ep(I, zz_=z, zo=zp[0]):
            if zz_ in I or m in I:
                return {}
            J = frozenset(I) | {zz_}
            coeff = O.r() ** 2 * Pinner(O, I, a) * L6.qfactor(S, O.lab(I), a, zo)
            return {J: coeff * O.eps(I, zz_) * O.br(I, J, O.sig())}

        def Ep_swapped(I, zz_=z, zo=zp[0]):
            if zo in I or m in I:
                return {}
            J = frozenset(I) | {zo}
            coeff = O.r() ** 2 * Pinner(O, I, a) * L6.qfactor(S, O.lab(I), a, zz_)
            return {J: coeff * O.eps(I, zo) * O.br(I, J, O.sig())}
        RP, ndP = O.edge(z, "phi")
        RPf = lambda I: RP.get(frozenset(I), {})
        b_rho = b_cong = b_cong_sw = b_id = 0
        for I in O.CL:
            rho_p = O.P(I).subs({O.xv(I, m): O.xv(I, a)})
            row = O.add((1, O.mul(O.dPhiL, Ep, I)), (1, O.mul(Ep, O.dPhiL, I)), (-1, {frozenset(I): rho_p * S.eI(I)}))
            b_rho += bool(row)
            diff = O.add((1, O.mul(k, O.Phi, I)), (-1, Ep(I)))
            H1 = O.divide_row(diff, O.zetap(I))
            if H1 is None:
                b_cong += 1
            diff2 = O.add((1, O.mul(k, O.Phi, I)), (-1, Ep_swapped(I)))
            b_cong_sw += O.divide_row(diff2, O.zetap(I)) is None
        # the displayed identity R_Phi Phi = Q' - [d_PhiL, H1']
        H1map = {}
        for I in O.CL:
            H1map[I] = O.divide_row(O.add((1, O.mul(k, O.Phi, I)), (-1, Ep(I))), O.zetap(I)) or {}
        H1f = lambda I: H1map.get(frozenset(I), {})
        for I in O.CL:
            xm = O.xv(I, m)
            Pu, du = O.P(I).polynomial(xm), O.zetap(I).polynomial(xm)
            q, rem = Pu.quo_rem(du)
            Qp = sum((O.D(cf) * xm ** i for i, cf in enumerate(q.list())), O.D.zero())
            row = O.add((1, O.mul(RPf, O.Phi, I)), (-1, {frozenset(I): Qp * S.eI(I)}),
                        (1, O.mul(O.dPhiL, H1f, I)), (1, O.mul(H1f, O.dPhiL, I)))
            b_id += bool(row)
        log("   3.3: [dPhiL, E'] = rho' fails %d; E' = k Phi mod zeta' fails %d/%d (control z<->z': %d/%d); "
            "R_Phi Phi = Q' - [dPhiL, H1'] fails %d" % (b_rho, b_cong, len(O.CL), b_cong_sw, len(O.CL), b_id))
    else:
        log("   3.3: not applicable (linkers %s)" % lk)
    # ---------------- Prop 3.4
    for sgn in (1, -1):
        hP = O.h_F1(sign=sgn)
        Fphi = {}
        nd4 = 0
        for I in O.CR:
            row = O.add((1, O.Phi(I)), (-1, O.mul(hP, O.dPhiL, I)), (1, O.mul(O.dPhiR, hP, I)))
            q = O.divide_row(row, O.zeta(I))
            if q is None:
                nd4 += 1
            else:
                Fphi[I] = q
        chain = None
        if nd4 == 0:
            Ff = lambda I: Fphi.get(frozenset(I), {})
            chain = sum(1 for I in O.CR if O.add((1, O.mul(O.dPhiR, Ff, I)), (1, O.mul(Ff, O.dPhiL, I))))
        log("   3.4 (sign %+d): non-divisible at %d/%d; F_Phi chain-map (d_PhiR F + F d_PhiL = 0) fails %s"
            % (sgn, nd4, len(O.CR), chain))


if __name__ == "__main__":
    t, n, red = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
    for w in sys.argv[4:]:
        run(t, n, red, parse_word(w))
