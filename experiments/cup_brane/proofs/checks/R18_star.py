"""
R18: (star) and Lemma 4.2 / Prop. 3.6(a) of 18.

For a one-twin word u = u'.n:
  * (star) Phi = zeta F + h d_L - d_R h on C_R, with h = -r_c E^ (the F1 formula) and with h of 06 Conjecture H;
  * Lemma 4.2: for f in {x_n, x_a, Q, s_c' (sum of the dots of a prefix-pair colour)}: f + delta f . h is a chain map
    of the tree cube C(u) (D M - M D = 0 at every source); negative controls f - delta f . h, f alone, x_b alone;
  * [h, x_a] = -zeta h;  delta Q = e  (Q - Q^tau = e zeta).

    sage -python R18_star.py TYPE RANK RED WORD [WORD ...]
"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from R18_lib import One, log, fs, parse_word, L6  # noqa


def run(t, n, red, word):
    O = One([t, n], red, word)
    m, a = O.m, O.a
    w = "".join(map(str, word))
    if O.N != 1:
        log(w, "N != 1, skipped"); return
    hF1 = O.h_F1()
    hH = O.h_H()
    st_F1 = O.star_defect(hF1)
    st_H = O.star_defect(hH)
    # compare h_F1 and h_H
    diff = sum(1 for I in O.CR if O.add((1, hF1(I)), (-1, hH(I))))
    log("%s red %d: prefix pairs %s | (star) with -r E^: %d/%d fail ; with Conj. H h: %d/%d fail ; h_F1 != h_H at %d sources"
        % (w, red, O.ppairs, len(st_F1), len(O.CR), len(st_H), len(O.CR), diff))
    h = hH if not st_H else (hF1 if not st_F1 else None)
    if h is None:
        log("   no h with (star) available"); return
    Q0, rho0, e = O.Qparts(frozenset())
    log("   Q(empty) =", Q0, " e =", e, " rho =", rho0.factor() if rho0 != 0 else 0)
    # delta Q = e ?  (Q - Q^tau)/zeta at the empty vertex
    I0 = frozenset()
    xa, xn = O.xv(I0, a), O.xv(I0, m)
    Qt = Q0.subs({xa: xn, xn: xa})
    dQ = (Q0 - Qt) // (xa - xn)
    log("   delta Q =", dQ, " (= e: %s)" % (dQ == e))

    def scalar_plus_h(poly_of_I, coeff_h):
        def M(I):
            row = {frozenset(I): poly_of_I(I) * O.S.eI(I)}
            if m in I and coeff_h != 0:
                row = O.add((1, row), (coeff_h, h(I)))
            return row
        return M

    tests = []
    tests.append(("x_n - h", lambda I: O.xv(I, m), -1))
    tests.append(("x_a + h", lambda I: O.xv(I, a), 1))
    tests.append(("Q + e h", lambda I: O.Qparts(I)[0], e))
    tests.append(("NEG x_n + h", lambda I: O.xv(I, m), 1))
    tests.append(("NEG x_n", lambda I: O.xv(I, m), 0))
    tests.append(("NEG Q", lambda I: O.Qparts(I)[0], 0))
    tests.append(("NEG Q - e h", lambda I: O.Qparts(I)[0], -e))
    tests.append(("NEG Q + 2e h", lambda I: O.Qparts(I)[0], 2 * e))
    for (y, b) in O.ppairs:
        tests.append(("s_%d = x_%d + x_%d" % (O.col(y), y, b), (lambda I, y=y, b=b: O.xv(I, y) + O.xv(I, b)), 0))
        tests.append(("NEG x_%d (pair member)" % b, (lambda I, b=b: O.xv(I, b)), 0))
    for name, f, ch in tests:
        bad = O.commutator_even(scalar_plus_h(f, ch))
        log("   %-22s chain map of C(u): fails at %d/%d sources" % (name, len(bad), len(O.V)))

    # general form of Lemma 4.2: Q + (delta Q) h with delta Q = zeta^{-1}(Q - Q^tau) a polynomial at the source
    def dQ_at(I):
        Q = O.Qparts(I)[0]
        xa_, xn_ = O.xv(I, a), O.xv(I, m)
        return (Q - Q.subs({xa_: xn_, xn_: xa_})) // (xa_ - xn_)

    def Qgen(I):
        row = {frozenset(I): O.Qparts(I)[0] * O.S.eI(I)}
        if m in I:
            row = O.add((1, row), (1, {K: dQ_at(I) * el for K, el in h(I).items()}))
        return row
    bad = O.commutator_even(Qgen)
    log("   %-22s chain map of C(u): fails at %d/%d sources" % ("Q + (delta Q) h", len(bad), len(O.V)))
    # [h, x_a] = -zeta h : h x_a(target) - x_a(source) h + zeta h = 0
    badc = 0
    for I in O.CR:
        row = O.add((1, O.rpoly(h, lambda K: O.xv(K, a))(I)), (-1, {K: O.xv(I, a) * el for K, el in h(I).items()}),
                    (1, {K: O.zeta(I) * el for K, el in h(I).items()}))
        badc += bool(row)
    log("   [h, x_a] = -zeta h: fails at %d/%d sources" % (badc, len(O.CR)))


if __name__ == "__main__":
    t, n, red = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
    for w in sys.argv[4:]:
        run(t, n, red, parse_word(w))
