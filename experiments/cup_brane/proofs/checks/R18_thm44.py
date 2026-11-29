"""
R18: Theorem 4.4 / Prop. 4.5 / Cor. 4.6 of 18 -- the recursive dot lemma through twin slots, built from the
statement of Theorem 4.4 alone:

    K_{f_n} = mu gamma_n k_n + [[-B, -zeta^{-1} omega],[0, A]],   A = 1 x K_{f_{n-1}},  B = K_{f_{n-1}} x 1,
    omega = h A + B h,

with k_n = Psi_n (block C_L -> C_R) at a slot without twin and k_n = a solution of [D, k] = Q + e h (own complete-
ansatz solver, R18_divstar) at a twin slot; f = sum_j gamma_j Q_j the triangular expansion (Q_j computed from the
bigons), mu the lcm of the denominators.  Checks [d, K] = mu f . id on the whole cube, reports omega (= 0? divisible?)
at every twin level, and negative controls.

    sage -python R18_thm44.py TYPE RANK RED WORD "s1+s2+..."      (f = sum of the dots of the listed slots)
"""
import sys, os, re
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from R18_lib import One, log, fs, parse_word, L6  # noqa
import R18_divstar as DS  # noqa


def Qform(t, n, red, word, j):
    """Q_j of slot j (top slot of word[:j]) as dict slot -> coefficient (polynomial in the parameters)"""
    O = One([t, n], red, word[:j])
    Q = O.Qparts(frozenset())[0]
    I0 = frozenset()
    out = {}
    rest = Q
    for s in range(1, j + 1):
        v = O.xv(I0, s)
        c = Q.coefficient({v: 1})
        # c may still involve dots only if Q is not linear
        out[s] = c
        rest -= c * v
    assert rest == 0, "Q_%d not a linear form: remainder %s" % (j, rest)
    return O, out


def embed(Osmall, Obig, el, Jbig, side):
    """element of the algebra of word[:n-1] -> algebra of word[:n], new strand n at the far left (L) / right (R)"""
    Sb = Obig.S
    cn = Obig.col(Obig.m)
    imgs = []
    for g in Osmall.D.gens():
        name = str(g)
        mt = re.match(r"x_(\d+)_(\d+)$", name)
        if mt and side == "L" and int(mt.group(1)) == cn:
            name = "x_%s_%d" % (mt.group(1), int(mt.group(2)) + 1)
        imgs.append(Sb.D(name))
    Braid = Sb.KLRW.KLRWBraid
    rs = Sb.state(Sb.labels(frozenset(Jbig)))
    out = Sb.KLRW.zero()
    for braid, coeff in el:
        wd = tuple(int(l) + (1 if side == "L" else 0) for l in braid.word())
        nb = Braid._element_constructor_(rs, wd)
        out += Sb.KLRW.term(nb, Sb.D(coeff(*imgs)))
    return out


def run(t, n, red, word, fslots, controls=True):
    top = len(word)
    w = "".join(map(str, word))
    # Q-forms and the triangular expansion
    Qf = {}
    for j in range(1, top + 1):
        Oj, q = Qform(t, n, red, word, j)
        Qf[j] = q
    FR = Oj.D.fraction_field()
    cur = {s: FR(0) for s in range(1, top + 1)}
    for s in fslots:
        cur[s] += 1
    gam = {}
    for j in range(top, 0, -1):
        gam[j] = cur[j] / FR(Qf[j][j])
        for s, c in Qf[j].items():
            cur[s] -= gam[j] * FR(c)
    assert all(v == 0 for v in cur.values())
    mu = Oj.D.one()
    for g in gam.values():
        dnm = Oj.D(g.denominator())
        mu = mu.lcm(dnm)
    mu = Oj.D(mu)
    mg = {j: Oj.D(FR(mu) * gam[j]) for j in gam}
    log("%s red %d, f = sum x_%s: mu = %s ; mu*gamma = %s" % (w, red, fslots, mu, {j: str(v) for j, v in mg.items()}))

    def build(variant):
        """variant: None | 'no_k' (drop mu gamma_n k_n at twin slots) | 'no_omega' | 'negB'"""
        K = {}               # on the cube of word[:n-1]
        Oprev = None
        info = []
        for lev in range(1, top + 1):
            O = One([t, n], red, word[:lev])
            m = O.m
            # A and B
            def A(I, K=K, Oprev=Oprev, O=O):
                if m in I or Oprev is None:
                    return {}
                return {J: embed(Oprev, O, el, J, "L") for J, el in K.get(frozenset(I), {}).items()}

            def B(I, K=K, Oprev=Oprev, O=O):
                if m not in I or Oprev is None:
                    return {}
                sgnB = -1 if variant == "negB" else 1
                return {frozenset(J) | {m}: sgnB * embed(Oprev, O, el, frozenset(J) | {m}, "R")
                        for J, el in K.get(frozenset(I) - {m}, {}).items()}
            newK = {}
            # natural part: diag(-B, A)
            for I in O.V:
                row = O.add((-1, B(I)), (1, A(I)))
                if row:
                    newK[I] = row
            if O.N == 0:
                kn = {I: O.Psi(I) for I in O.CL}
                info.append((lev, "no twin"))
            else:
                h = O.h_F1() if not O.ppairs else O.h_H()
                zf = [y for y in O.linkers() if O.is_free(y)][0]
                R, nd = O.edge(zf)
                assert not nd
                kk, nv = DS.solve_divstar(O, R, h, verbose=False)
                if kk is None:
                    log("   level %d: (Div*) has NO solution" % lev)
                    return None, info
                kn = kk
                # omega = h A + B h  on C_R
                om_zero, om_div = True, True
                for I in O.CR:
                    row = O.add((1, O.mul(h, A, I)), (1, O.mul(B, h, I)))
                    if row:
                        om_zero = False
                        q = O.divide_row(row, O.zeta(I))
                        if q is None:
                            om_div = False
                        elif variant != "no_omega":
                            newK[I] = O.add((1, newK.get(I, {})), (-1, q))
                info.append((lev, "twin a=%d, omega = 0: %s, omega divisible by zeta: %s, prefix pairs %s"
                             % (O.a, om_zero, om_div, O.ppairs)))
                if not om_div:
                    return None, info
            coef = O.D(str(mg[lev]))
            if not (variant == "no_k" and O.N == 1):
                for I, row in kn.items():
                    if row:
                        newK[I] = O.add((1, newK.get(I, {})), (coef, row))
            K, Oprev = newK, O
        return (K, Oprev), info

    def check(res):
        K, O = res
        f = lambda I: sum((O.xv(I, s) for s in fslots), O.D.zero()) * mu
        Kf = lambda I: K.get(frozenset(I), {})
        bad = 0
        for I in O.V:
            row = O.add((1, O.mul(O.d, Kf, I)), (1, O.mul(Kf, O.d, I)), (-1, {frozenset(I): f(I) * O.S.eI(I)}))
            bad += bool(row)
        return bad, len(O.V)

    res, info = build(None)
    for x in info:
        log("   level %d: %s" % x)
    if res is None:
        log("   recursion stopped"); return
    bad, nv = check(res)
    log("   [d, K] = mu f . id : fails at %d/%d sources" % (bad, nv))
    if controls:
        for v in ("no_k", "no_omega", "negB"):
            r2, _ = build(v)
            if r2 is None:
                log("   control %-9s: recursion stopped" % v); continue
            b2, _ = check(r2)
            log("   control %-9s: fails at %d/%d sources" % (v, b2, nv))


if __name__ == "__main__":
    t, n, red = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
    word = parse_word(sys.argv[4])
    fsl = [int(x) for x in sys.argv[5].split("+")]
    run(t, n, red, word, fsl)
