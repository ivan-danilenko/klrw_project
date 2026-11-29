"""
R19 -- Theorem 19.1 on F1 words that VIOLATE (H) (the theorem makes no claim there): which of (a)-(d) fail, at which
states (A, Z, Z') of the source, and what the defect looks like.  Rule D / Rule X read literally from 16's tables with
z = innermost free linker, z' = the other (or as given).
    sage -python R19_violate.py TYPE RANK RED WORD [z zp]
"""
import sys, os, importlib
from collections import defaultdict, Counter
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
RL = importlib.import_module("R19_lib")
L = RL.L


def main(ct, red, word, z=None, zp=None):
    W = RL.F1Word(ct, red, word, z=z, zp=zp)
    S, n, a, z, zp = W.S, W.n, W.a, W.z, W.zp
    print("word %s (%s, red %d): a=%d linkers=%s free=%s z=%s z'=%s lam=%s" % (
        "".join(map(str, word)), "".join(map(str, ct)), red, a, W.linkers, W.free, z, zp, W.lam))
    V = W.verts(); CL = W.CL(); CR = W.CR()
    D = {I: W.d(I) for I in V}
    dL = lambda I: D[I] if n not in I else {}
    dR = lambda I: RL.restrict(D[I], lambda K: n in K) if n in I else {}
    Q = {I: W.Q(I) for I in V}
    xn0 = W.X(frozenset(), n)
    print("  deg_{x_n} P = %d, deg_{x_n} Q = %d, e = %s" % (W.P(frozenset()).degree(xn0), Q[frozenset()].degree(xn0), W.e_coef()))
    dQ = {I: W.deltaQ(I) for I in CR}
    print("  delta Q = e at every source: %s ; delta Q = %s" % (all(dQ[I] == W.e_coef() for I in CR), dQ[frozenset({n})]))
    st = lambda I: "%d%d%d" % (a in I, z in I, (zp in I) if zp else 0)
    # (a)
    Rm = {I: W.R_closed(I) for I in CL}
    kz = {I: {J: -W.r * v for J, v in W.kappa_z(I).items()} for I in CL}
    dLk = RL.compose(W, dL, lambda J: kz.get(J, {}), CL)
    kdR = RL.compose(W, lambda I: kz[I], dR, CL)
    bad_a = Counter()
    for I in CL:
        zp_ = W.X(I, n) - W.X(I, a)
        lhs = {J: zp_ * v for J, v in Rm[I].items()}
        rhs = RL.add(W, (1, W.Psi(I)), (-1, dLk[I]), (1, kdR[I]))
        if RL.add(W, (1, lhs), (-1, rhs)):
            bad_a[st(I)] += 1
    ac = RL.compose(W, dL, lambda J: Rm.get(J, {}), CL)
    ac2 = RL.compose(W, lambda I: Rm[I], dR, CL)
    nac = sum(1 for I in CL if RL.add(W, (1, ac[I]), (1, ac2[I])))
    print("  (a) closed-form R: division fails at sources by state %s; anti-chain fails at %d" % (dict(bad_a), nac))
    hE = {I: W.h_E(I) for I in CR}
    try:
        HY = {I: W.ruleD(I) for I in CL}
        HX = {I: W.ruleX(I) for I in CR}
    except Exception as ex:
        print("  Rule D / Rule X not defined:", repr(ex)); return
    K = {}
    for I in CL:
        K[I] = RL.add(W, (1, Rm[I]), (1, HY[I]))
    for I in CR:
        K[I] = HX[I]
    DK = RL.compose(W, lambda I: D[I], lambda J: K[J], V)
    KD = RL.compose(W, lambda I: K[I], lambda J: D[J], V)
    bad = defaultdict(Counter)
    example = {}
    for I in V:
        tot = RL.add(W, (1, DK[I]), (1, KD[I]))
        exp = {I: Q[I] * S.eI(I)}
        if n in I:
            exp = RL.add(W, (1, exp), (1, {J: dQ[I] * v for J, v in hE[I].items()}))
        diff = RL.add(W, (1, tot), (-1, exp))
        for J, v in diff.items():
            eq = ("(b)" if n not in J else "LR") if n not in I else ("(c)" if n in J else "(d)")
            bad[eq][st(I)] += 1
            key = (eq, st(I), "diag" if J == I else "off")
            if key not in example:
                example[key] = (sorted(I), sorted(J), L.describe_el(S, v)[:4])
    for eq in ("(b)", "(c)", "(d)", "LR"):
        print("  %s failing components by source state: %s" % (eq, dict(bad[eq]) if bad[eq] else "none"))
    for key, (I, J, terms) in sorted(example.items()):
        print("    example %s state %s %s: %s -> %s : %s" % (key[0], key[1], key[2], I, J, terms))


if __name__ == "__main__":
    t, rank, red, word = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), tuple(int(ch) for ch in sys.argv[4])
    z = int(sys.argv[5]) if len(sys.argv) > 5 else None
    zp = int(sys.argv[6]) if len(sys.argv) > 6 else None
    main([t, rank], red, word, z, zp)
