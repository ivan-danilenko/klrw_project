"""
R19 -- Theorem 19.1 (a)-(e) in the KLRW algebra, own implementation (R19_lib), at every vertex of C(u).
    sage -python R19_assembled.py TYPE RANK RED WORD [controls]
(a) zeta' R = Psi - d_L k + k d_R with R = R^psi + R_1 (closed form), and d_L R + R d_R = 0;
    control: R without R_1.
(h) h = -r_c Ehat equals the C_R -> C_L block of 06 Def 6.2 (18 Prop 3.0(a)).
(b) R F + [d_L, H^Y] = Q on C_L;  (c) F R + [d_R, H^X] = Q on C_R;  (d) F H^Y + H^X F = (delta Q) h;
(e) [D, k] = Qtilde = Q + (delta Q) h on all of C(u), k = [[H^X, 0], [R, H^Y]].
Controls (with 'controls'): each of D1..D4, X1..X4 sign-flipped, R_1 dropped, (delta Q) h dropped from the RHS.
"""
import sys, os, time, importlib
from collections import defaultdict
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
RL = importlib.import_module("R19_lib")


def run(ct, red, word, controls=False, out=print):
    t0 = time.time()
    W = RL.F1Word(ct, red, word)
    S, n, a, z, zp = W.S, W.n, W.a, W.z, W.zp
    out("word %s (%s, red %d): n=%d a=%d linkers=%s free=%s z=%s z'=%s lam=%s Pa_deg=%s" % (
        "".join(map(str, word)), "".join(map(str, ct)), red, n, a, W.linkers, W.free, z, zp, W.lam, W.Pa_deg))
    V = W.verts(); CL = W.CL(); CR = W.CR()
    D = {I: W.d(I) for I in V}
    dL = lambda I: D[I] if n not in I else {}
    dR = lambda I: RL.restrict(D[I], lambda K: n in K) if n in I else {}
    Fm = lambda I: RL.restrict(D[I], lambda K: n not in K) if n in I else {}
    e = W.e_coef()
    Q = {I: W.Q(I) for I in V}
    xn0 = W.X(frozenset(), n)
    degQ = Q[frozenset()].degree(xn0)
    out("  e = %s ; deg_{x_n} Q = %d ; Q(empty) = %s" % (e, degQ, Q[frozenset()]))
    dQ = {I: W.deltaQ(I) for I in CR}
    out("  delta Q (at the empty+n vertex) = %s ; equals e: %s" % (dQ[frozenset({n})], all(dQ[I] == e for I in CR)))
    res = {}
    # (h)
    hE = {I: W.h_E(I) for I in CR}
    hG = {I: W.h_G(I) for I in CR}
    bad = [I for I in CR if RL.add(W, (1, hE[I]), (-1, hG[I]))]
    res["h=-rEhat=G-block"] = len(bad)
    # (a)
    def check_edge(with_R1):
        Rm = {I: W.R_closed(I, with_R1) for I in CL}
        kz = {I: {J: -W.r * v for J, v in W.kappa_z(I).items()} for I in CL}
        dLk = RL.compose(W, dL, lambda J: kz.get(J, {}), CL)
        kdR = RL.compose(W, lambda I: kz[I], dR, CL)
        nb = 0
        for I in CL:
            zp_ = W.X(I, n) - W.X(I, a)
            lhs = {J: zp_ * v for J, v in Rm[I].items()}
            rhs = RL.add(W, (1, W.Psi(I)), (-1, dLk[I]), (1, kdR[I]))
            if RL.add(W, (1, lhs), (-1, rhs)):
                nb += 1
        ac = RL.compose(W, dL, lambda J: Rm.get(J, {}), CL)
        ac2 = RL.compose(W, lambda I: Rm[I], dR, CL)
        nac = sum(1 for I in CL if RL.add(W, (1, ac[I]), (1, ac2[I])))
        return nb, nac, Rm
    nb, nac, Rm = check_edge(True)
    res["(a) zeta'R = Psi - dLk + kdR"] = nb
    res["(a) dL R + R dR = 0"] = nac
    if controls:
        nb0, nac0, _ = check_edge(False)
        res["CONTROL (a) without R_1: division fails at"] = nb0
    def full(flipD=(), flipX=(), with_R1=True, with_eh=True, Rmap=None):
        Rm_ = Rmap if Rmap is not None else {I: W.R_closed(I, with_R1) for I in CL}
        HY = {I: W.ruleD(I, flip=flipD) for I in CL}
        HX = {I: W.ruleX(I, flip=flipX) for I in CR}
        K = {}
        for I in CL:
            K[I] = RL.add(W, (1, Rm_[I]), (1, HY[I]))
        for I in CR:
            K[I] = HX[I]
        DK = RL.compose(W, lambda I: D[I], lambda J: K[J], V)
        KD = RL.compose(W, lambda I: K[I], lambda J: D[J], V)
        nbad = {"(b)": 0, "(c)": 0, "(d)": 0, "LR": 0}
        for I in V:
            tot = RL.add(W, (1, DK[I]), (1, KD[I]))
            exp = {I: Q[I] * S.eI(I)}
            if n in I and with_eh:
                exp = RL.add(W, (1, exp), (1, {J: dQ[I] * v for J, v in hE[I].items()}))
            diff = RL.add(W, (1, tot), (-1, exp))
            if n not in I:
                if RL.restrict(diff, lambda J: n not in J):
                    nbad["(b)"] += 1
                if RL.restrict(diff, lambda J: n in J):
                    nbad["LR"] += 1
            else:
                if RL.restrict(diff, lambda J: n in J):
                    nbad["(c)"] += 1
                if RL.restrict(diff, lambda J: n not in J):
                    nbad["(d)"] += 1
        return nbad
    nb = full()
    res["(b) (Div)_Y"] = nb["(b)"]; res["(c) (Div)_X"] = nb["(c)"]; res["(d) Z = dQ h"] = nb["(d)"]
    res["(e) [D,k] = Qtilde (sources failing)"] = sum(nb.values())
    out("  vertices %d (C_L %d, C_R %d)" % (len(V), len(CL), len(CR)))
    for k_, v in res.items():
        out("  %-48s failing sources: %d" % (k_, v))
    if controls:
        for nm in ("D1", "D2", "D3", "D4"):
            nb = full(flipD=(nm,))
            out("  CONTROL %s flipped: failing sources (b) %d, (d) %d" % (nm, nb["(b)"], nb["(d)"]))
        for nm in ("X1", "X2", "X3", "X4"):
            nb = full(flipX=(nm,))
            out("  CONTROL %s flipped: failing sources (c) %d, (d) %d" % (nm, nb["(c)"], nb["(d)"]))
        nb = full(with_R1=False)
        out("  CONTROL R_1 dropped: failing (b) %d, (c) %d, LR %d" % (nb["(b)"], nb["(c)"], nb["LR"]))
        nb = full(with_eh=False)
        out("  CONTROL (delta Q) h dropped from RHS: failing (d) %d" % nb["(d)"])
    out("  time %.1fs" % (time.time() - t0))
    return res


if __name__ == "__main__":
    t, rank, red, word = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), tuple(int(ch) for ch in sys.argv[4])
    run([t, rank], red, word, controls=("controls" in sys.argv[5:]))
