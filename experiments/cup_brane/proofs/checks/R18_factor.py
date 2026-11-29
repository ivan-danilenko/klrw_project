"""
R18: a route to (star) for (M2) words whose prefix has pairs.  If  G(w) = G^' . Gamma_H  (first G^' = diag(G'x1, 1xG'),
the comparison map of the prefix extended, then Gamma_H = (zeta on C_R, 1 on C_L, h_H), h_H of 06 Conjecture H),
then (star) for h_H follows from 06 Thm 6.2 and the injectivity of the triangular G^'.  Test that factorisation
(G(w) by own implementation of 06 Def. 6.2 for all pairs of w), and (star) for h_H directly.

    sage -python R18_factor.py TYPE RANK RED WORD [WORD ...]
"""
import sys, os, itertools
from collections import defaultdict
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from R18_lib import One, log, parse_word, L6  # noqa


def G_full(O, I):
    """06 Def. 6.2 for all pairs of w (prefix pairs and the pair (a, m))"""
    I = frozenset(I)
    pairs = list(O.ppairs) + ([(O.a, O.m)] if O.a else [])
    avail = [(y, b) for (y, b) in pairs if y not in I and b in I]
    out = defaultdict(lambda: O.zero)
    for k in range(len(avail) + 1):
        for F in itertools.combinations(avail, k):
            img = {b: y for (y, b) in F}
            J = frozenset(img.get(x, x) for x in I)
            coeff = O.D(L6.perm_sign([img.get(s, s) for s in sorted(I)]))
            for (y, b) in F:
                coeff *= -O.r(O.col(y))
            for (y, b) in pairs:
                if b in I and (y, b) not in F:
                    coeff *= O.xv(I, y) - O.xv(I, b)
            for (y, b), (y2, b2) in itertools.combinations(sorted(F), 2):
                if y < y2 < b < b2 and O.adj(O.col(y), O.col(y2)):
                    c1, c2 = O.col(y), O.col(y2)
                    coeff *= O.S.t(c1, c2) * O.xv(I, b) + O.S.t(c2, c1) * O.xv(I, y2)
            out[J] += coeff * O.br(I, J, O.sig(*F))
    return O.nz(dict(out))


def run(t, n, red, word):
    O = One([t, n], red, word)
    w = "".join(map(str, word))
    hH = O.h_H()
    m = O.m

    def Gam(I):
        if m not in I:
            return {frozenset(I): O.S.eI(I)}
        return O.add((1, {frozenset(I): O.zeta(I) * O.S.eI(I)}), (1, hH(I)))
    bad = sum(1 for I in O.V if O.add((1, G_full(O, I)), (-1, O.mul(O.Gp, Gam, I))))
    # sanity: 06 Thm 6.2 for my G_full:  d_Phi G = G d
    badG = sum(1 for I in O.V if O.add((1, O.mul(O.S.dPhi, lambda J: G_full(O, J), I)), (-1, O.mul(lambda J: G_full(O, J), O.d, I))))
    st = O.star_defect(hH)
    log("%s red %d (prefix pairs %s): d_Phi G = G d fails %d; G(w) = G^'.Gamma_H fails at %d/%d; (star) for h_H fails %d"
        % (w, red, O.ppairs, badG, bad, len(O.V), len(st)))


if __name__ == "__main__":
    t, n, red = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
    for w in sys.argv[4:]:
        run(t, n, red, parse_word(w))
