"""
F18 -- 18 Remark 6.2 (post-referee, C9): for a one-twin (M2) word u = u'.n and a free linker z, the component of the
division edge at the empty vertex is exactly the bare move:
     Psi(0) - d_L k(0) + k d_R(0)  =  zeta'(0) . beta(0 -> {n}; id)       (zeta' = x_n - x_a, d_L(0) = 0),
i.e. R(0 -> {n}) = bare move, with no term of the bijection (a n).  Also printed: the (a n)-part of Psi(0) alone
(= -r_c X(0), non-zero) as a control, and the same identity for every non-free linker (expected to fail).

    sage -python F18_prop61.py TYPE RANK RED WORD [WORD ...]
"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from F18_lib import One, log, parse_word, L6  # noqa


def run(t, n, red, word):
    O = One([t, n], red, word)
    w = "".join(map(str, word))
    S, m, a = O.S, O.m, O.a
    E0 = frozenset()
    ident = tuple(range(1, m + 1))
    sig = list(ident)
    sig[a - 1], sig[m - 1] = m, a
    Psi0 = O.bracket(E0, {m}, ident)
    bare = S.term_element(E0, {m}, ident)
    zp = O.xv(E0, m) - O.xv(E0, a)
    lk = [z for z in range(a + 1, m) if O.adj(O.col(z), O.c)]
    res = []
    for z in lk:
        free = O.col(z) != red and not any(y != a and (O.col(y) == O.col(z) or O.adj(O.col(y), O.col(z)))
                                           for y in range(1, z))
        Z = frozenset({z, m})
        kap0 = O.bracket(E0, Z, sig)                      # eps_z(0) = 1
        k0 = -S.r(O.c) * kap0
        dRZ = O.dR(Z).get(frozenset({m}), S.KLRW.zero())
        lhs = Psi0 + k0 * dRZ
        ok = (lhs - (zp * S.eI(E0)) * bare).is_zero()
        res.append("z=%d (%s): R(0) = bare move %s" % (z, "free" if free else "not free", ok))
    ctrl = (Psi0 - (zp * S.eI(E0)) * bare).is_zero()
    log("%s (%s%d red %d), prefix pairs %s: %s | control Psi(0) = zeta' bare (no k): %s"
        % (w, t, n, red, O.pp, "; ".join(res), ctrl))


if __name__ == "__main__":
    t, n, red = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
    for w in sys.argv[4:]:
        run(t, n, red, parse_word(w))
