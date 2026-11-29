"""
19 -- the assembled statement (Div*) of 18 Prop. 3.6 in the KLRW algebra, by direct composition on the whole cube C(u)
of an F1 word u (06_lib tree formula, all components D = d_L, d_R, F):

    [D, k] = D k + k D  ==  Q~ := Q id + e h          (h in the block C_R -> C_L),
    k = [[H^X, 0], [R, H^Y]]:  k(I) = R(I) + H^Y(I) on C_L,  k(I) = H^X(I) on C_R,

with the closed forms of 19 (R = bare move + R1, Rule D, Rule X; c = 0), at EVERY vertex of the cube.  Also: d_L R + R d_R = 0
(18 Thm. 2.8) at every source of C_L.  Negative controls: the sign of one of D1..D4, X1..X4 flipped; R1 dropped;
the h-term of Q~ dropped (i.e. testing [D, k] = Q id); Rule X replaced by Rule X' (16_sigma1) must PASS (same map).
    sage -python 19_assembled.py TYPE,RANK,RED,WORD ... [--nocontrols]
"""
import sys, os, time, importlib
from collections import defaultdict
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
L19 = importlib.import_module("19_lib")
log = L19.log


def kmap(W, flip=None, drop_R1=False, HXfun=None):
    n = W.n

    def k(I):
        I = frozenset(I)
        if n not in I:
            R = W.R_closed(I)
            if drop_R1:
                R = {K: x for K, x in R.items() if K == I | {n}}
            return W.add(R, W.HY(I, flip))
        return HXfun(I) if HXfun else W.HX(I, flip)
    return k


def check(W, k, with_h=True):
    S = W.S
    D = lambda I: S.d(frozenset(I))
    bad = 0
    for I in L19.L6.subsets(W.n):
        lhs = W.add(W.compose(D, k, I), W.compose(k, D, I))
        rhs = W.Qrow(I)
        if with_h and W.n in I:
            rhs = W.add(rhs, W.eh(I))
        if W.diff(lhs, rhs, I):
            bad += 1
    return bad


def main(ct, red, word, controls=True):
    t0 = time.time()
    W = L19.F1(ct, red, word, reference=False)
    nv = 2 ** W.n
    anti = sum(1 for I in W.CL() if W.add(W.compose(W.dL, W.R_closed, I), W.compose(W.R_closed, W.dR, I)))
    bad = check(W, kmap(W))
    out = "  %s red %d (a=%d z=%d z'=%d n=%d): R anti-chain fails at %d/%d; [D,k] = Q~ fails at %d/%d vertices  %s" % (
        "".join(map(str, word)), red, W.a, W.z, W.zp, W.n, anti, nv // 2, bad, nv, "EXACT" if bad == 0 and anti == 0 else "FAIL")
    if controls:
        negs = []
        for fl in ("D1", "D2", "D3", "D4", "X1", "X2", "X3", "X4"):
            negs.append("%s:%d" % (fl, check(W, kmap(W, flip=(fl,)))))
        negs.append("noR1:%d" % check(W, kmap(W, drop_R1=True)))
        negs.append("no-eh:%d" % check(W, kmap(W), with_h=False))
        out += " | controls (failing vertices): " + " ".join(negs)
        Xs = W.HXsigma() if len(word) <= 8 else None
        if Xs is not None:
            out += " | with Rule X' (16_sigma1): fails at %d" % check(W, kmap(W, HXfun=lambda I: Xs.Hdiv(frozenset(I))))
    log(out + " [%.0fs]" % (time.time() - t0))
    return bad == 0 and anti == 0


if __name__ == "__main__":
    ctrl = "--nocontrols" not in sys.argv
    for spec in [s for s in sys.argv[1:] if not s.startswith("--")]:
        t, rk, red, w = spec.split(",")
        main([t, int(rk)], int(red), [int(ch) for ch in w], ctrl)
