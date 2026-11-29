"""
F18 -- R3 of R18: which conjugated bigon is a chain endomorphism of the tree cube C(u)?
For a one-twin (M2) word u = u'.n and h = h_H (which satisfies (star): F18_factor.py), test at every source:
    Q + (deltaQ) h         (deltaQ = zeta^{-1}(Q - Q^tau), a polynomial at the source)   -- 18 Lemma 4.2 (revised)
    Q + e1 h, Q + e2 h     (e1 = x_n-coefficient of Q, e2 = its leading x_n-coefficient)  -- 18 Lemma 4.2 (old form)
    controls: Q alone, Q - (deltaQ) h, x_n + h;  and x_n - h, x_a + h (always chain maps).
Prints deg_{x_n} P and whether the pairing identity holds at n (then deg = 3, Q linear, deltaQ = e).

    sage -python F18_star.py TYPE RANK RED WORD [WORD ...]
"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from F18_lib import One, log, parse_word  # noqa


def run(t, n, red, word):
    O = One([t, n], red, word)
    w = "".join(map(str, word))
    S, m, a = O.S, O.m, O.a
    h = O.h_H()
    st = len(O.star_defect(h))
    A_n = sum(1 for y in range(1, m) if O.adj(O.col(y), O.c))
    pairing = (1 if O.c == red else 0) + A_n - 2 == 1
    I0 = frozenset()
    P0 = O.P_at(I0)
    Q0, _ = O.Q_at(I0)
    xn = O.xv(I0, m)
    dQ0 = O.deltaQ_at(I0)
    log("%s (%s%d red %d): (star) for h_H fails %d/%d; deg_{x_n} P = %d; pairing identity at n: %s; "
        "deg_{x_n} Q = %d" % (w, t, n, red, st, len(O.CR), P0.degree(xn), pairing, Q0.degree(xn)))
    log("   Q(empty) =", Q0)
    log("   deltaQ(empty) =", dQ0)

    def e1_at(I):
        return O.Q_at(I)[0].coefficient({O.xv(I, m): 1})

    def e2_at(I):
        Q = O.Q_at(I)[0]
        xv = O.xv(I, m)
        return Q.coefficient({xv: Q.degree(xv)})
    log("   e1(empty) =", e1_at(I0), "| e2(empty) =", e2_at(I0), "| deltaQ = e1:", dQ0 == e1_at(I0))

    def M(diag, coef):
        """diag: I -> polynomial; coef: I -> polynomial or None; M = diag.id + coef.h (block C_R -> C_L)"""
        def f(I):
            I = frozenset(I)
            row = {I: diag(I) * S.eI(I)}
            if m in I and coef is not None:
                row = O.add((1, row), (1, O.at_source(I, coef(I), h(I))))
            return row
        return f
    Q = lambda I: O.Q_at(I)[0]
    tests = [
        ("Q + (deltaQ) h", Q, O.deltaQ_at),
        ("Q + e1 h", Q, e1_at),
        ("Q + e2 h", Q, e2_at),
        ("NEG Q", Q, None),
        ("NEG Q - (deltaQ) h", Q, lambda I: -O.deltaQ_at(I)),
        ("x_n - h", lambda I: O.xv(I, m), lambda I: -S.D.one()),
        ("x_a + h", lambda I: O.xv(I, a), lambda I: S.D.one()),
        ("NEG x_n + h", lambda I: O.xv(I, m), lambda I: S.D.one()),
    ]
    for name, dg, cf in tests:
        bad = O.is_chain_endo(M(dg, cf))
        log("   %-22s chain endomorphism of C(u): fails at %d/%d sources" % (name, len(bad), len(O.V)))


if __name__ == "__main__":
    t, n, red = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
    for w in sys.argv[4:]:
        run(t, n, red, parse_word(w))
