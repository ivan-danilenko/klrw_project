"""
R18: independent check of 18 section 2 (L1): Lemmas 2.2, 2.4, 2.5, 2.6, Remark 2.7, Theorem 2.8, for every linker
(free or not) of a one-twin word.

    sage -python R18_l1.py TYPE RANK RED WORD [WORD ...]

Per (word, linker z) prints:  free?  (a) Psi = zeta' Psi^psi - r X exactly   (b) kappa bracket = basis braid
(c) Koszul [dPhi, Y_z] = P_z on C_L and C_R   (d) X = dPhiL kappa - kappa dPhiR mod zeta'   (e) (1xG')kappa = kappa(G'x1)
(f) tree division exact, R anti-chain, (1xG')R = R_Phi(G'x1)   negative controls: k with sign flipped at the empty
vertex only, k with global sign flipped.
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
    S, m = O.S, O.m
    out = []
    if O.N != 1:
        log("word %s red %d: N = %d, skipped" % ("".join(map(str, word)), red, O.N))
        return out
    a = O.a
    lk = O.linkers()
    pair = {j: O.pairing(j) for j in [a, m] + lk}
    log("word %s red %d: a=%d m=%d linkers %s free %s; pairing at a,m,linkers %s; prefix pairs %s"
        % ("".join(map(str, word)), red, a, m, lk, [z for z in lk if O.is_free(z)], pair, O.ppairs))
    # (a) Lemma 2.2 exactly
    bad_a = 0
    for I in O.CL:
        J = frozenset(I) | {m}
        lab = O.lab(I)
        wd = L6.reduced_word(lab, S.labels(J))
        psipsi, lab2 = S.word_el(lab, wd, intertwine=False)
        assert lab2 == S.labels(J)
        lhs = O.Psi(I)[J]
        rhs = O.zetap(I) * psipsi - O.r() * O.Xh(I)[J]
        if not (lhs - rhs).is_zero():
            bad_a += 1
    # tree/phi edges with every linker
    for z in lk:
        free = O.is_free(z)
        kz = O.kappa(z)
        # (b)
        kb = O.kappa(z, basis=True)
        bad_b = sum(1 for I in O.CL if O.add((1, kz(I)), (-1, kb(I))))
        # (c) Koszul of one slot on C_L and C_R
        def YL(I, z=z):
            if z in I or m in I:
                return {}
            J = frozenset(I) | {z}
            return {J: O.eps(I, z) * O.br(I, J, O.sig())}

        def YR(I, z=z):
            if z in I or m not in I:
                return {}
            J = frozenset(I) | {z}
            return {J: O.eps(I, z) * O.br(I, J, O.sig())}
        bad_c = 0
        for I in O.CL:
            row = O.add((1, O.mul(O.dPhiL, YL, I)), (1, O.mul(YL, O.dPhiL, I)), (-1, {frozenset(I): Pinner(O, I, z) * S.eI(I)}))
            bad_c += bool(row)
        for I in O.CR:
            row = O.add((1, O.mul(O.dPhiR, YR, I)), (1, O.mul(YR, O.dPhiR, I)), (-1, {frozenset(I): Pinner(O, I, z) * S.eI(I)}))
            bad_c += bool(row)
        # (d) X = dPhiL kappa - kappa dPhiR  mod zeta'
        bad_d = 0
        for I in O.CL:
            row = O.add((1, O.Xh(I)), (-1, O.mul(O.dPhiL, kz, I)), (1, O.mul(kz, O.dPhiR, I)))
            if O.divide_row(row, O.zetap(I)) is None:
                bad_d += 1
        # (e) Lemma 2.6 exactly
        bad_e = sum(1 for I in O.CL if O.add((1, O.mul(O.Gp, kz, I)), (-1, O.mul(kz, O.Gp, I))))
        # (f) tree division, anti-chain, intertwining with G'
        R, nd = O.edge(z, "tree")
        anti = None
        inter = None
        if not nd:
            Rf = lambda I: R.get(frozenset(I), {})
            anti = sum(1 for I in O.CL if O.add((1, O.mul(O.dL, Rf, I)), (1, O.mul(Rf, O.dR, I))))
            RP, ndP = O.edge(z, "phi")
            if not ndP:
                RPf = lambda I: RP.get(frozenset(I), {})
                inter = sum(1 for I in O.CL if O.add((1, O.mul(O.Gp, Rf, I)), (-1, O.mul(RPf, O.Gp, I))))
            else:
                inter = "R_Phi not divisible at %d" % len(ndP)
        # negative controls
        k0 = O.kmap(z)
        kneg0 = lambda I: ({K: -el for K, el in k0(I).items()} if not I else k0(I))
        num0 = lambda I: O.add((1, O.Psi(I)), (-1, O.mul(O.dL, kneg0, I)), (1, O.mul(kneg0, O.dR, I)))
        neg0 = sum(1 for I in O.CL if O.divide_row(num0(I), O.zetap(I)) is None)
        _, ndg = O.edge(z, "tree", sign=-1)
        res = dict(word="".join(map(str, word)), red=red, z=z, free=free, a=bad_a, b=bad_b, c=bad_c, d=bad_d, e=bad_e,
                   f_nondiv=len(nd), f_anti=anti, f_inter=inter, neg_empty=neg0, neg_global=len(ndg), nCL=len(O.CL))
        log("  z=%d free=%s | (a) %d  (b) %d  (c) %d  (d) %d  (e) %d  | (f) nondiv %d/%d anti-chain fails %s G'-intertwining fails %s"
            " | neg: k flipped at {} -> nondiv %d ; k flipped globally -> nondiv %d"
            % (z, free, bad_a, bad_b, bad_c, bad_d, bad_e, len(nd), len(O.CL), anti, inter, neg0, len(ndg)))
        out.append(res)
    return out


if __name__ == "__main__":
    t, n, red = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
    for w in sys.argv[4:]:
        run(t, n, red, parse_word(w))
