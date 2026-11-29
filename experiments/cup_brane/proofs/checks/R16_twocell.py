"""
R16 -- Lemma 3.3 of 16 (the 2-cell): test of its hypothesis [h, g] = 0 at every twin level of the recursion, and of
the identity it needs for the full C_R -> C_L block when [h, g] != 0.

At a level u = u'.n of 16's recursion (16_dotrec.DotRec), N_n = 1 (twin a), f = gamma_n Q_n + g, A = iota_L K(u', g),
B = iota_R K(u', g), h = 11's transport row (14_onestack.OneStack.h), omega = h A + B h.  The C_R -> C_L block of
[D, K] = f requires
      d_R kappa + kappa d_L = B F - F A - gamma_n Theta,        Theta := F H^Y_div + H^X_div F.
Lemma 3.3's identity (proved, any g):  zeta (B F - F A) = [h, g] - (d_R omega + omega d_L),   [h,g] := h g - g h.
With kappa := -zeta^{-1} omega the block holds iff  [h, g] = zeta gamma_n Theta  (given exact division).
This script computes, at every source I of C_R(n):
   (i)   [h, g](I)       (is it 0?  Lemma 3.3 assumes it),
   (ii)  Theta(I)        ("the gamma_n part needs no 2-cell": is Theta = 0?),
   (iii) [h, g] - zeta gamma_n Theta,
   (iv)  the identity of Lemma 3.3 itself: zeta(BF - FA) - [h,g] + d_R omega + omega d_L = 0.

    sage -python R16_twocell.py TYPE RANK RED WORD          # WORD = the full stack word w; the recursion runs on w'
"""
import os, sys, time, importlib
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
T = importlib.import_module("16_lib")
DR = importlib.import_module("16_dotrec")
RU = importlib.import_module("16_rules")
L6 = importlib.import_module("06_lib")
log = T.log


def level_report(D, label):
    O = D.O
    z = O.zero
    n = D.n
    if D.N != 1:
        return
    a = O.same[0]
    B_ = D.B
    g = D.g
    ga = g.coefficient({B_.X[a]: 1}) if g != 0 else 0
    gdot = lambda I: D.D(g, I)
    A = lambda J: D.Ksub(J, "L") if n not in J else {}
    Bf = lambda J: D.Ksub(J, "R") if n in J else {}
    WY, WX = D.WY, D.WX
    nz = dict(hg=0, theta=0, resid=0, ident=0)
    for I in O.CR():
        h = O.h(I)
        hg = {}
        for J, x in h.items():
            hg[J] = x * (gdot(J) * O.eI(J))     # h then g: right multiplication by g e_J (an algebra product)
        hg = T.addrows(hg, {J: (gdot(I) * O.eI(I)) * x for J, x in h.items()}, coeffs=[1, -1])
        theta = T.addrows(T.compose(O.F, WY.Hdiv, I, z), T.compose(WX.Hdiv, O.F, I, z))
        gn = D.D(D.gn, I)
        zeta = O.zeta(I)
        resid = T.addrows(hg, {K: zeta * gn * x for K, x in theta.items()}, coeffs=[1, -1])
        om = lambda V: T.addrows(T.compose(O.h, A, V, z), T.compose(Bf, O.h, V, z))
        lhs = T.addrows(T.compose(Bf, O.F, I, z), T.compose(O.F, A, I, z), coeffs=[1, -1])
        ident = T.addrows({K: zeta * x for K, x in lhs.items()}, hg, T.compose(O.dR, om, I, z), T.compose(om, O.dL, I, z),
                          coeffs=[1, -1, 1, 1])
        nz["hg"] += bool(hg)
        nz["theta"] += bool(theta)
        nz["resid"] += bool(resid)
        nz["ident"] += bool(ident)
    log("  %s level u=%s (n=%d, twin a=%d): gamma_n=%s, x_a-coefficient of g = %s;  over %d sources of C_R(n): "
        "[h,g] != 0 at %d, Theta != 0 at %d, [h,g] - zeta gamma_n Theta != 0 at %d, Lemma-3.3 identity fails at %d" % (
            label, "".join(map(str, D.word)), n, a, D.gn, ga, len(O.CR()), nz["hg"], nz["theta"], nz["resid"], nz["ident"]))
    return nz


def xi_check(ct, red, word, sign=1):
    """the f-independent local identity  Xi := zeta (F H^Y_div + H^X_div F) + [h, Q] = 0  on C_R of the word (top slot m),
    H^Y_div = Rule D (16_rules.OneTwin), H^X_div = Rule X' (16_sigma1.OneTwinXsigma).  [h,g] = -gamma_n [h, Q_n] for
    g = f - gamma_n Q_n with f central on C(u); so Xi = 0 is exactly what kappa = -zeta^{-1} omega needs."""
    SG = importlib.import_module("16_sigma1")
    WY = RU.OneTwin(ct, red, word)
    WX = SG.OneTwinXsigma(ct, red, word)
    O = WY.O
    z = O.zero
    bad = 0
    nzh = 0
    self_counts = dict(theta_eh=0, comm=0)
    for I in O.CR():
        h = O.h(I)
        Qd = lambda J: WY.Q(J) * O.eI(J)
        hQ = T.addrows({J: x * Qd(J) for J, x in h.items()}, {J: Qd(I) * x for J, x in h.items()}, coeffs=[1, -1])
        theta = T.addrows(T.compose(O.F, WY.Hdiv, I, z), T.compose(WX.Hdiv, O.F, I, z))
        zeta = O.zeta(I)
        xi = T.addrows({K: zeta * x for K, x in theta.items()}, hQ, coeffs=[1, sign])
        bad += bool(xi)
        nzh += bool(hQ)
        # the clean form: Theta = e h  (e = x_m-coefficient of Q, 16's signed e)
        ed = WY.D(WY.e, I)
        th_eh = T.addrows(theta, {J: ed * x for J, x in h.items()}, coeffs=[1, -1])
        # and the commutator formula [h, g] = -g_a zeta h for g = x_a (g_a = 1)
        xa = O.S.dotvar(O.S.labels(I), list(O.S.labels(I)).index(WY.a) + 1)
        hxa = T.addrows({J: x * (O.S.dotvar(O.S.labels(J), list(O.S.labels(J)).index(WY.a) + 1) * O.eI(J)) for J, x in h.items()},
                        {J: (xa * O.eI(I)) * x for J, x in h.items()}, {J: zeta * x for J, x in h.items()}, coeffs=[1, -1, 1])
        self_counts["theta_eh"] += bool(th_eh)
        self_counts["comm"] += bool(hxa)
    log("  xi %s red %d: [h,Q] != 0 at %d, Xi = zeta(F H^Y_div + H^X_div F) %s [h,Q] != 0 at %d of %d sources of C_R" % (
        "".join(map(str, word)), red, nzh, "+" if sign == 1 else "-", bad, len(O.CR())))
    log("     Theta = F H^Y_div + H^X_div F = e h fails at %d; [h, x_a] = -zeta h fails at %d (e = %s)" % (
        self_counts["theta_eh"], self_counts["comm"], WY.e))
    return bad


def walk(D, label="top"):
    out = []
    while D is not None:
        if D.N == 1:
            out.append(level_report(D, label))
        D = D.sub
        label = "sub"
    return out


def nondiv_report(D):
    while D is not None:
        log("   level %s: non-divisible terms dropped in kappa = %s" % ("".join(map(str, D.word)), D.kappa_nondiv))
        D = D.sub


if __name__ == "__main__":
    if sys.argv[1] == "xi":
        BR = importlib.import_module("R16_batch_ruled")
        tot = 0
        for ct, red, word in BR.words(sys.argv[2]):
            t0 = time.time()
            tot += bool(xi_check(ct, red, word))
            if len(sys.argv) > 3 and sys.argv[3] == "neg":
                xi_check(ct, red, word, sign=-1)
        log("SUMMARY xi: words with Xi != 0: %d" % tot)
        sys.exit(0)
    ct = [sys.argv[1], int(sys.argv[2])]
    red = int(sys.argv[3])
    word = [int(ch) for ch in sys.argv[4]]
    t0 = time.time()
    FD = DR.FullDatum(ct, red, word, "Y")
    log("word %s red %d: M = %s, c0 = %s" % (sys.argv[4], red, FD.M, FD.c0))
    walk(FD.DR)
    bad = FD.check()
    log("  full datum check: fails at %d sources" % len(bad))
    nondiv_report(FD.DR)
    log("done [%.1fs]" % (time.time() - t0))
