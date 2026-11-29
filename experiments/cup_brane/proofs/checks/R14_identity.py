"""
R14 (referee of 14/15) -- independent check of the ingredients of 14 Prop. 2.1 and of the identity itself on words
the authors did not use.

For a stack word w (innermost first), red k, last slot m, on the one-stack cube (06_lib.Setup: tree differential):
  (a) product rule   Psi(I) Phi(I + m) = P(I) e_I  for I in C_L          (Psi, Phi, P built HERE from generators)
  (b) naturality      d_L Psi = - Psi d_R  on C_L                           (components I -> K + m)
  (c) the hypothesis (*)  Phi = zeta F + h d_L - d_R h  on C_R,  h = 11's transport row (14_onestack.OneStack.h)
  (d) the identity of Prop. 2.1  zeta Psi F + d_L (Psi h) + (Psi h) d_L = P  on C_L (with MY Psi, P, zeta)
  negative control: (d) with Psi h replaced by -Psi h.

    sage -python R14_identity.py D 4 1 124321
"""
import os
import sys
import time
import importlib
from collections import defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
OS = importlib.import_module("14_onestack")


def log(*a):
    print(*a, flush=True)


def main():
    t, rank, red, word = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), [int(ch) for ch in sys.argv[4]]
    t0 = time.time()
    O = OS.OneStack([t, rank], red, word)
    S = O.S
    m = S.m
    c = S.col(m)
    zero = S.KLRW.zero()
    E = S.ct

    def adjc(a, b):
        from degree_model import edges
        return frozenset((a, b)) in edges(E)

    def gen(lab, i):
        a, b = lab[i - 1], lab[i]
        ps, new = S.psi(lab, i)
        if a != "W" and b != "W" and S.col(a) == S.col(b):
            el = (S.dot(lab, i) - S.dot(lab, i + 1)) * ps - S.r(S.col(a)) * S.e(lab)
            return el, new
        return ps, new

    def move(lab, letters):
        el = S.e(lab)
        for i in letters:
            g, lab = gen(lab, i)
            el = el * g
        return el, lab

    def x(lab, slot):
        return S.dotvar(lab, list(lab).index(slot) + 1)

    def q(lab, z):
        xm = x(lab, m)
        if z == "W":
            return S.u(red) * xm if c == red else S.D.one()
        cz = S.col(z)
        if cz == c:
            return S.r(c) ** 2
        if adjc(c, cz):
            return S.t(c, cz) * xm + S.t(cz, c) * x(lab, z)
        return S.D.one()

    CL = O.CL()
    CR = O.CR()
    psi, phi = {}, {}
    for I in CL:
        lab = S.labels(I)
        assert lab[0] == m
        el, lab2 = move(lab, list(range(1, len(lab))))
        assert lab2 == S.labels(I | {m})
        psi[I] = el
    for J in CR:
        lab = S.labels(J)
        assert lab[-1] == m
        el, lab2 = move(lab, list(range(len(lab) - 1, 0, -1)))
        assert lab2 == S.labels(J - {m})
        phi[J] = el
    # (a)
    bad_a = 0
    for I in CL:
        lab = S.labels(I)
        P = S.D.one()
        for z in lab:
            if z != m:
                P *= q(lab, z)
        if psi[I] * phi[I | {m}] != P * S.e(lab):
            bad_a += 1
    log("%s %d red %d word %s: |C_L| = %d" % (t, rank, red, sys.argv[4], len(CL)))
    log("  (a) Psi Phi = P on C_L fails at %d/%d" % (bad_a, len(CL)))
    # (b) naturality: (d_L Psi)(I -> K+m) = sum_K d_L(I->K) Psi(K);  (Psi d_R)(I -> K+m) = Psi(I) d_R(I+m -> K+m)
    bad_b = 0
    for I in CL:
        acc = defaultdict(lambda: zero)
        for K, a in O.dL(I).items():
            acc[K | {m}] += a * psi[K]
        for K2, b in O.dR(I | {m}).items():
            acc[K2] += psi[I] * b
        bad_b += any(not v.is_zero() for v in acc.values())
    log("  (b) d_L Psi + Psi d_R = 0 fails at %d/%d" % (bad_b, len(CL)))

    def zeta(lab):
        zz = S.D.one()
        for a in O.same:
            zz *= x(lab, a) - x(lab, m)
        return zz
    # (c) (*) on C_R:  Phi(J) e(J -> J-m) = zeta F + h d_L - d_R h
    bad_c = 0
    for J in CR:
        acc = defaultdict(lambda: zero)
        acc[J - {m}] += phi[J]
        for K, a in O.F(J).items():
            acc[K] -= zeta(S.labels(J)) * a
        for K, a in O.h(J).items():
            for K2, b in O.dL(K).items():
                acc[K2] -= a * b
        for K, a in O.dR(J).items():
            for K2, b in O.h(K).items():
                acc[K2] += a * b
        bad_c += any(not v.is_zero() for v in acc.values())
    log("  (c) hypothesis (*) Phi = zeta F + h d_L - d_R h fails at %d/%d sources of C_R" % (bad_c, len(CR)))
    # (d) identity, and the negative control
    for sgn, name in ((1, "identity"), (-1, "negative control (-Psi h)")):
        bad = 0
        PsiH = {}
        for I in CL:
            row = defaultdict(lambda: zero)
            for K, b in O.h(I | {m}).items():
                row[K] += psi[I] * b
            PsiH[I] = {K: v for K, v in row.items() if not v.is_zero()}
        for I in CL:
            lab = S.labels(I)
            acc = defaultdict(lambda: zero)
            for K, a in O.F(I | {m}).items():
                acc[K] += zeta(lab) * psi[I] * a
            for K, a in O.dL(I).items():
                for K2, b in PsiH[K].items():
                    acc[K2] += sgn * a * b
            for K, a in PsiH[I].items():
                for K2, b in O.dL(K).items():
                    acc[K2] += sgn * a * b
            P = S.D.one()
            for z in lab:
                if z != m:
                    P *= q(lab, z)
            acc[I] -= P * S.e(lab)
            bad += any(not v.is_zero() for v in acc.values())
        log("  (d) %s: zeta Psi F + [d_L, Psi h] = P fails at %d/%d" % (name, bad, len(CL)))
    log("  [%.1fs]" % (time.time() - t0))


if __name__ == "__main__":
    main()
