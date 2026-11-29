"""
18 (round 2) -- the identity needed by the recursive dot lemma at a twin slot (18 section 4):
      Z := F H^Y_div + H^X_div F  ==  c * e * h      (maps C_R -> C_L),
e = x_m-coefficient of Q = floor(P / zeta zeta'), h = 11's transport row (14_onestack), H^Y_div = 16's Rule D,
H^X_div = eps sigma(Rule D) eps (16 section 3.2'), F = tree formula.  Reports the scalar c (expected constant).
Also: [d, Z - c e h] = 0 is checked implicitly (it is a theorem, 18 section 4).
Negative control: the same comparison with h replaced by the pure exchange alone (forests dropped), where they differ.

    sage -python 18_zeh.py TYPE RANK RED WORD
"""
import os, sys, time, importlib
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
T = importlib.import_module("16_lib")
RU = importlib.import_module("16_rules")
SG = importlib.import_module("16_sigma1")
L6 = importlib.import_module("06_lib")


def log(*a):
    print(*a, flush=True)


def main(ct, red, word):
    t0 = time.time()
    O = T.onestack(ct, red, word)
    B = T.Bigons(ct, red, word)
    S, m = O.S, O.m
    WY = RU.OneTwin(ct, red, word)
    WX = SG.OneTwinXsigma(ct, red, word)
    e, _ = B.e_c0(m)
    z = O.zero
    ratios = set()
    nbad, ncomp = 0, 0
    for I in O.CR():
        Z = T.addrows(T.compose(O.F, WY.Hdiv, I, z), T.compose(WX.Hdiv, O.F, I, z))
        ed = B.to_dot(B.Rg(e), S, S.labels(I))
        H = {K: ed * x for K, x in O.h(I).items()}
        keys = set(Z) | set(H)
        for K in keys:
            zk, hk = Z.get(K, z), H.get(K, z)
            ncomp += 1
            if zk.is_zero() and hk.is_zero():
                continue
            # find c with zk = c * hk
            found = None
            for cand in (1, -1, 2, -2):
                if (zk - cand * hk).is_zero():
                    found = cand
                    break
            if found is None:
                nbad += 1
            else:
                ratios.add(found)
    log("  %s red %d: e = %s ; components %d ; Z != c e h at %d ; ratios found %s [%.0fs]"
        % ("".join(map(str, word)), red, e, ncomp, nbad, sorted(ratios), time.time() - t0))


if __name__ == "__main__":
    main([sys.argv[1], int(sys.argv[2])], int(sys.argv[3]), [int(ch) for ch in sys.argv[4]])


def negctrl(ct, red, word):
    """Z with the sign of H^X_div flipped, and Z with H^X_div = 0: both must differ from e h."""
    O = T.onestack(ct, red, word)
    B = T.Bigons(ct, red, word)
    S, m = O.S, O.m
    WY = RU.OneTwin(ct, red, word)
    WX = SG.OneTwinXsigma(ct, red, word)
    e, _ = B.e_c0(m)
    z = O.zero
    out = []
    for name, cx in (("H^X sign flipped", -1), ("H^X = 0", 0)):
        bad = 0
        for I in O.CR():
            Z = T.addrows(T.compose(O.F, WY.Hdiv, I, z), T.compose(WX.Hdiv, O.F, I, z), coeffs=[1, cx]) if cx else T.compose(O.F, WY.Hdiv, I, z)
            ed = B.to_dot(B.Rg(e), S, S.labels(I))
            H = {K: ed * x for K, x in O.h(I).items()}
            if T.addrows(Z, H, coeffs=[1, -1]):
                bad += 1
        out.append("%s: Z != e h at %d sources" % (name, bad))
    log("  NEGCTRL %s red %d: %s" % ("".join(map(str, word)), red, "; ".join(out)))


if __name__ == "__main__" and len(sys.argv) > 5 and sys.argv[5] == "neg":
    negctrl([sys.argv[1], int(sys.argv[2])], int(sys.argv[3]), [int(ch) for ch in sys.argv[4]])


def divcheck(ct, red, word):
    """(Div)_Y with Rule D and (Div)_X with Rule X' (16), at every source: the other two blocks of (Div*)."""
    O = T.onestack(ct, red, word)
    S = O.S
    WY = RU.OneTwin(ct, red, word)
    WX = SG.OneTwinXsigma(ct, red, word)
    z = O.zero
    bY = len(WY.check_hdiv())
    bX = 0
    for I in O.CR():
        lhs = T.addrows(T.compose(O.F, WY.R, I, z), T.compose(O.dR, WX.Hdiv, I, z), T.compose(WX.Hdiv, O.dR, I, z))
        if T.addrows(lhs, {I: WY.Q(I) * O.eI(I)}, coeffs=[1, -1]):
            bX += 1
    log("  DIV %s red %d: (Div)_Y fails at %d/%d, (Div)_X fails at %d/%d" % ("".join(map(str, word)), red, bY, len(O.CL()), bX, len(O.CR())))


if __name__ == "__main__" and len(sys.argv) > 5 and sys.argv[5] == "div":
    divcheck([sys.argv[1], int(sys.argv[2])], int(sys.argv[3]), [int(ch) for ch in sys.argv[4]])
