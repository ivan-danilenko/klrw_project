"""
14 discovery: with (R, k) from 14_khom (Psi = zeta' R + d k - k d), test whether
    H := quo_{x_m}( Psi h + zeta k F , zeta zeta' )      satisfies   R F + d_L H + H d_L = Q := quo_{x_m}(P, zeta zeta')
on C_L, and report the defect.

    python3 14_hquo.py TYPE RANK RED WORD
"""
import os, sys, importlib
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
O14 = importlib.import_module("14_onestack")
KH = importlib.import_module("14_khom")
TH = importlib.import_module("14_theta")
log = O14.log


def run(ct, red, word):
    O, km, Rm = KH.run(ct, red, word, sparse=True)
    S = O.S
    k = TH.maps_from(O, km)
    R = TH.maps_from(O, Rm)
    Y = O14.Ydiv(O)
    Hc = {}

    def H(I):
        if I not in Hc:
            T = O.add(O.compose(O.Psi, O.h, I), {K: O.zeta(I) * x for K, x in O.compose(k, O.F, I).items()})
            Hc[I], _ = O14.quo_rem_row(O, I, T, O.zeta(I) * Y.zp(I))
        return Hc[I]
    bad = 0
    for I in O.CL():
        lhs = O.add(O.compose(R, O.F, I), O.compose(O.dL, H, I), O.compose(H, O.dL, I))
        dfc = O.add(lhs, {I: Y.Q(I) * O.eI(I)}, coeffs=[1, -1])
        if dfc:
            bad += 1
            if bad <= 3:
                log("  defect at", sorted(I), [(sorted(K), KH.describe(S, I, K, x)) for K, x in dfc.items()])
    log("H = quo(Psi h + zeta k F, zeta zeta'):  R F + [d, H] = Q fails at %d of %d sources" % (bad, len(O.CL())))


if __name__ == "__main__":
    run([sys.argv[1], int(sys.argv[2])], int(sys.argv[3]), [int(ch) for ch in sys.argv[4]])
