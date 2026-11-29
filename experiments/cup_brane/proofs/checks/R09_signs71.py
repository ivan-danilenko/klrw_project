"""
R09 referee: the signs in 09 Theorem 7.1(b),(d).

Theorem 7.1 (09) uses tree-formula envelopes with the product sign of PROOFS Prop. 6 and claims:
  (b) sigma*rho^X (x) 1_Y : a -> b''  and  sigma * 1_X (x) rho^Y : b' -> c  are anti-chain maps,
      sigma = (-1)^{hdeg} of the source;
  (d) G = lam sigma rho^X + mu sigma rho^Y + G_BB is an anti-chain map iff d G_BB + G_BB d = -/+(lam P_X - mu P_Y).
12's envelopes (global numbering) carry exactly the Prop. 6 signs.  This script tests, by direct composition:
  * the block a -> b'' of  d f + f d  for f = (-1)^{|U|} rho^X;
  * the block b' -> c   of  d f + f d  for f = (-1)^{|U|} rho^Y   (09's claim)
    and for f = (-1)^{|U_X|} rho^Y (my repair: the Koszul sign of moving g_p past the generators of Y);
  * for c(p) occurring once: R(U) = F^X G_AB + G_BC F^Y at U in b' with G_AB = sigma rho^X, G_BC = sigma rho^Y
    (lam = mu = 1), compared with +-(P_X - P_Y) and +-(P_X + P_Y).

    python3 R09_signs71.py A 3 2 [D 6 1 ...]
"""
import sys
import os
import importlib
from collections import Counter

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
L = importlib.import_module("12_lib")


def log(*a):
    print(*a, flush=True)


def run(t, rank, node, maxsteps=None):
    P = L.Poset.minuscule(t, rank, node)
    ctx = L.Ctx(P)
    log("case %s%d omega_%d" % (t, rank, node))
    tot = Counter()
    for n, (J, p) in enumerate(P.adjacent_steps()):
        if maxsteps is not None and n >= maxsteps:
            break
        st = L.StepData(ctx, J, p)
        S, T = st.S, st.T
        srcs = list(S.vertices())
        a = [U for U in srcs if p not in U]
        bp = [U for U in srcs if p in U]
        UX = lambda U: len([q for q in U if q in st.J])

        def fX(U):
            return (-1) ** len(U) * L.element(S, U, T, U, 1)

        def fY(U, rep):
            s = (-1) ** len(U) if rep == "09" else (-1) ** UX(U)
            return s * L.element(S, U, T, U, 1)

        # block a -> b''
        badX = 0
        for U in a:
            acc = {}
            for u, x in S.d(U).items():          # u in a
                acc[u] = acc.get(u, ctx.zero) + x * fX(u)
            for w, y in T.d(U).items():          # w in b'' (p not in U)
                acc[w] = acc.get(w, ctx.zero) + fX(U) * y
            badX += any(not v.is_zero() for v in acc.values())
        res = {}
        for rep in ("09", "repair"):
            bad = 0
            for U in bp:
                acc = {}
                for u, x in S.d(U).items():
                    if p in u:                   # stay in b'
                        acc[u] = acc.get(u, ctx.zero) + x * fY(u, rep)
                for w, y in T.d(U).items():
                    if p in w:                   # stay in c
                        acc[w] = acc.get(w, ctx.zero) + fY(U, rep) * y
                bad += any(not v.is_zero() for v in acc.values())
            res[rep] = bad
        msg = "  step %d J=%s p=%s |K'|=%d: a->b'' defect at %d/%d sources; b'->c defect: 09 sign %d/%d, repaired sign %d/%d" % (
            n, ",".join(sorted(J, key=lambda q: int(q[1:]))) or "-", p, len(st.Kp), badX, len(a), res["09"], len(bp), res["repair"], len(bp))
        tot["X bad"] += badX > 0
        tot["Y09 bad"] += res["09"] > 0
        tot["Yrep bad"] += res["repair"] > 0
        tot["steps"] += 1
        # (d) for a unique colour
        if sum(1 for q in P.elems if P.colour[q] == P.colour[p]) == 1:
            kinds = Counter()
            for U in bp:
                FX = S.d(U)[U - {p}]                    # b' -> a
                GAB = (-1) ** (len(U) - 1) * L.element(S, U - {p}, T, U - {p}, 1)
                GBC = (-1) ** len(U) * L.element(S, U, T, U, 1)
                FY = T.d(U)[U - {p}]                    # c -> b''
                R = FX * GAB + GBC * FY
                # bare composites (no signs): P_X e = m^X_p rho^X, P_Y e = rho^Y m^Y_p  (Thm 7.1(c))
                PXe = L.element(S, U, S, U - {p}, 1) * L.element(S, U - {p}, T, U - {p}, 1)
                PYe = L.element(S, U, T, U, 1) * L.element(T, U, T, U - {p}, 1)
                assert FX == PXe.parent()(0) + (1 if FX == L.element(S, U, S, U - {p}, 1) else -1) * L.element(S, U, S, U - {p}, 1)
                found = None
                for s1 in (1, -1):
                    for s2 in (1, -1):
                        if R == s1 * PXe + s2 * PYe:
                            found = (s1, s2)
                kinds["R = (%s)P_X + (%s)P_Y, |U_Y| %s" % (found[0] if found else "?", found[1] if found else "?",
                      "even" if (len(U) - 1 - UX(U)) % 2 == 0 else "odd")] += 1
            msg += "\n      (d), lam = mu = 1, G_AB = sigma rho^X, G_BC = sigma rho^Y: " + str(dict(kinds))
        log(msg)
    log("SUMMARY %s%d w%d: %s" % (t, rank, node, dict(tot)))


if __name__ == "__main__":
    args = sys.argv[1:]
    for i in range(0, len(args), 3):
        run(args[i], int(args[i + 1]), int(args[i + 2]))
