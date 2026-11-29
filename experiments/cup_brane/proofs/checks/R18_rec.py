"""
R18: the dot lemma by the recursion of 18 Thm 4.4 (generalised from R18_thm44: f an arbitrary central linear form
given as dict slot -> coefficient), and the one-stack data (R, H) of a stack word, for the assembly test.

    build_K(t, n, red, word, fdict)  -> (K, O, mu): [d, K] = mu f on C(word), K a dict I -> dict J -> element
    onestack(t, n, red, word, side)  -> dict with R, H, alpha (= mu e), O   (side "X": F R + [d_R, H] = alpha x_m on C_R;
                                                                            side "Y": R F + [d_L, H] = alpha x_m on C_L)
"""
import sys, os, re
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from R18_lib import One, log, fs, L6  # noqa
import R18_divstar as DS  # noqa
from R18_thm44 import Qform, embed  # noqa


def expansion(t, n, red, word, fdict):
    top = len(word)
    Qf = {}
    Oj = None
    for j in range(1, top + 1):
        Oj, q = Qform(t, n, red, word, j)
        Qf[j] = q
    D = Oj.D
    FR = D.fraction_field()
    cur = {s: FR(0) for s in range(1, top + 1)}
    for s, c in fdict.items():
        cur[s] += FR(D(str(c)))
    gam = {}
    for j in range(top, 0, -1):
        gam[j] = cur[j] / FR(Qf[j][j])
        for s, c in Qf[j].items():
            cur[s] -= gam[j] * FR(c)
    assert all(v == 0 for v in cur.values()), cur
    mu = D.one()
    for g in gam.values():
        mu = mu.lcm(D(g.denominator()))
    mg = {j: D(FR(mu) * gam[j]) for j in gam}
    return mu, mg


def build_K(t, n, red, word, fdict, variant=None):
    word = tuple(word)
    top = len(word)
    if top == 0:
        return {}, None, 1
    mu, mg = expansion(t, n, red, word, fdict)
    K, Oprev = {}, None
    for lev in range(1, top + 1):
        O = One([t, n], red, word[:lev])
        m = O.m

        def A(I, K=K, Oprev=Oprev, O=O, m=m):
            if m in I or Oprev is None:
                return {}
            return {J: embed(Oprev, O, el, J, "L") for J, el in K.get(frozenset(I), {}).items()}

        def B(I, K=K, Oprev=Oprev, O=O, m=m):
            if m not in I or Oprev is None:
                return {}
            return {frozenset(J) | {m}: embed(Oprev, O, el, frozenset(J) | {m}, "R")
                    for J, el in K.get(frozenset(I) - {m}, {}).items()}
        newK = {}
        for I in O.V:
            row = O.add((-1, B(I)), (1, A(I)))
            if row:
                newK[I] = row
        coef = O.D(str(mg[lev]))
        if O.N == 0:
            kn = {I: O.Psi(I) for I in O.CL}
        elif O.N == 1:
            if coef != 0:
                h = O.h_F1() if not O.ppairs else O.h_H()
                zf = [y for y in O.linkers() if O.is_free(y)][0]
                R, nd = O.edge(zf)
                assert not nd
                kk, nv = DS.solve_divstar(O, R, h, verbose=False)
                assert kk is not None, "(Div*) not solvable at level %d" % lev
                kn = kk
            else:
                kn = {}
                h = O.h_F1() if not O.ppairs else O.h_H()
            for I in O.CR:
                row = O.add((1, O.mul(h, A, I)), (1, O.mul(B, h, I)))
                if row:
                    q = O.divide_row(row, O.zeta(I))
                    assert q is not None, "omega not divisible"
                    newK[I] = O.add((1, newK.get(I, {})), (-1, q))
        else:
            raise ValueError("N >= 2")
        if coef != 0:
            for I, row in kn.items():
                if row:
                    newK[I] = O.add((1, newK.get(I, {})), (coef, row))
        K, Oprev = newK, O
    return K, Oprev, mu


def onestack(t, n, red, word, side):
    """one-stack datum of the stack word (side X: on C_R; side Y: on C_L)"""
    word = tuple(word)
    O = One([t, n], red, word)
    m = O.m
    Q, rho, e = O.Qparts(frozenset())
    # c_0 = Q - e x_m as a dict over the prefix slots
    I0 = frozenset()
    c0 = {}
    for s in range(1, m):
        c = Q.coefficient({O.xv(I0, s): 1})
        if c != 0:
            c0[s] = c
    K, Opre, mu = build_K(t, n, red, word[:-1], c0)
    mu = O.D(str(mu))
    if O.N == 0:
        R = {I: O.Psi(I) for I in O.CL}
        Hdiv = {}
    else:
        h = O.h_F1() if not O.ppairs else O.h_H()
        zf = [y for y in O.linkers() if O.is_free(y)][0]
        R, nd = O.edge(zf)
        assert not nd
        kk, nv = DS.solve_divstar(O, R, h, verbose=False)
        assert kk is not None
        if side == "Y":
            Hdiv = {I: {J: el for J, el in kk.get(I, {}).items() if m not in J} for I in O.CL}
        else:
            Hdiv = {I: {J: el for J, el in kk.get(I, {}).items() if m in J} for I in O.CR}
    H = {}
    if side == "Y":
        for I in O.CL:
            row = {J: mu * el for J, el in Hdiv.get(I, {}).items()}
            if Opre is not None:
                row = O.add((1, row), (-1, {J: embed(Opre, O, el, J, "L") for J, el in K.get(frozenset(I), {}).items()}))
            H[I] = row
    else:
        for I in O.CR:
            row = {J: mu * el for J, el in Hdiv.get(I, {}).items()}
            if Opre is not None:
                row = O.add((1, row), (1, {frozenset(J) | {m}: embed(Opre, O, el, frozenset(J) | {m}, "R")
                                         for J, el in K.get(frozenset(I) - {m}, {}).items()}))
            H[I] = row
    Rm = {I: {J: mu * el for J, el in row.items()} for I, row in R.items()}
    alpha = mu * e
    # check the one-stack equation
    Rf = lambda I: Rm.get(frozenset(I), {})
    Hf = lambda I: H.get(frozenset(I), {})
    bad = 0
    if side == "Y":
        for I in O.CL:
            row = O.add((1, O.mul(Rf, O.F, I)), (1, O.mul(O.dL, Hf, I)), (1, O.mul(Hf, O.dL, I)),
                        (-1, {frozenset(I): alpha * O.xv(I, m) * O.S.eI(I)}))
            bad += bool(row)
    else:
        for I in O.CR:
            row = O.add((1, O.mul(O.F, Rf, I)), (1, O.mul(O.dR, Hf, I)), (1, O.mul(Hf, O.dR, I)),
                        (-1, {frozenset(I): alpha * O.xv(I, m) * O.S.eI(I)}))
            bad += bool(row)
    anti = sum(1 for I in O.CL if O.add((1, O.mul(O.dL, Rf, I)), (1, O.mul(Rf, O.dR, I))))
    return dict(O=O, R=Rm, H=H, alpha=alpha, mu=mu, e=e, bad=bad, anti=anti)
