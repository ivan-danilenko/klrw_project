"""
19 -- the closed forms of section 2 of proofs/19_div_star_F1.md against the reference implementations, at every source:
  (a) d_L, d_R are the bracket sums (2.1)               [06_lib tree formula]
  (b) R = beta(I->I+n; id) - r lc_a eps_a eps_z [x]_{I->I-a+{z,n}}  (Prop. 2.3)   [14_rdiv division edge]
  (c) F = beta(I->I-n; id) + sum_j c_j beta(I->I-{j,n}+a; x)  (2.3)              [06_lib tree formula]
  (d) h = -r eps_a(I-n) [x]_{I->I-n+a}  (2.4)                                     [11_transport]
  (e) Rule D (19 2.4) = 16_rules.OneTwin.Hdiv
  (f) Rule X (19 4.1) = Rule X' (16_sigma1, eps sigma(Rule D) eps)                [the two X-side candidates agree]
negative controls: (b) without the correction term, (d) with the opposite sign.
    sage -python 19_closed.py TYPE RANK RED WORD
"""
import sys, os, time, importlib
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
L19 = importlib.import_module("19_lib")
log = L19.log


def main(ct, red, word):
    t0 = time.time()
    W = L19.F1(ct, red, word)
    bad = dict(dL=0, dR=0, R=0, F=0, h=0, D=0, X=0, negR=0, negh=0)
    for I in W.CL():
        bad["dL"] += W.diff(W.dL(I), W.dL_closed(I), I)
        bad["R"] += W.diff(W.Rref(I), W.R_closed(I), I)
        bare = {I | {W.n}: W.basis(I, I | {W.n}, W.one)}
        bad["negR"] += W.diff(W.Rref(I), bare, I)
        bad["D"] += W.diff(W.WY.Hdiv(I), W.HY(I), I)
    Xs = W.HXsigma()
    for I in W.CR():
        bad["dR"] += W.diff(W.dR(I), W.dR_closed(I), I)
        bad["F"] += W.diff(W.F(I), W.F_closed(I), I)
        bad["h"] += W.diff(W.h_ref(I), W.h_closed(I), I)
        bad["negh"] += W.diff(W.h_ref(I), {K: -x for K, x in W.h_closed(I).items()}, I)
        bad["X"] += W.diff(Xs.Hdiv(I), W.HX(I), I)
    nL, nR = len(W.CL()), len(W.CR())
    ok = all(bad[k] == 0 for k in ("dL", "dR", "R", "F", "h", "D", "X"))
    log("  %s red %d (a=%d z=%d z'=%d n=%d): mismatches dL %d/%d dR %d/%d R %d/%d F %d/%d h %d/%d RuleD %d/%d RuleX=X' %d/%d"
        " | controls: bare R differs at %d, -h differs at %d  %s [%.0fs]"
        % ("".join(map(str, word)), red, W.a, W.z, W.zp, W.n, bad["dL"], nL, bad["dR"], nR, bad["R"], nL, bad["F"], nR,
           bad["h"], nR, bad["D"], nL, bad["X"], nR, bad["negR"], bad["negh"], "OK" if ok else "FAIL", time.time() - t0))
    return ok


if __name__ == "__main__":
    if "," in sys.argv[1]:            # several specs TYPE,RANK,RED,WORD
        for spec in sys.argv[1:]:
            t, rk, red, w = spec.split(",")
            main([t, int(rk)], int(red), [int(ch) for ch in w])
    else:
        main([sys.argv[1], int(sys.argv[2])], int(sys.argv[3]), [int(ch) for ch in sys.argv[4]])
