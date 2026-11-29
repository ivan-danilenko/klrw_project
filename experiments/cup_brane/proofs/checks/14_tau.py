"""
14 discovery: with R, k (14_khom2) and H (14_hsolve) in the Psi-gauge, print
    tau := M (Psi h + zeta k F) - zeta zeta' H        (a null-homotopy of M (P - zeta zeta' e x_m) on C_L)
term by term, to see whether it is a Koszul-type combination of reverse moves of prefix slots.

    python3 14_tau.py TYPE RANK RED WORD [M=...] [maxdots=1] [npairs=2]
"""
import os, sys, importlib
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
O14 = importlib.import_module("14_onestack")
KH = importlib.import_module("14_khom")
K2 = importlib.import_module("14_khom2")
HS = importlib.import_module("14_hsolve")
TH = importlib.import_module("14_theta")
log = O14.log


def run(ct, red, word, M=None, maxdots=1, npairs=2):
    O, km, Rm = K2.run(ct, red, word)
    O2, Hm = HS.run(ct, red, word, M=M, maxdots=maxdots, npairs=npairs)
    S = O.S
    Mm = S.D(M) if M else S.D.one()
    k = TH.maps_from(O, km)
    H = TH.maps_from(O, Hm)
    Y = O14.Ydiv(O)
    for I in O.CL():
        T = O.add(O.compose(O.Psi, O.h, I), {K: O.zeta(I) * x for K, x in O.compose(k, O.F, I).items()})
        zz = O.zeta(I) * Y.zp(I)
        tau = O.add({K: Mm * x for K, x in T.items()}, {K: zz * x for K, x in H(I).items()}, coeffs=[1, -1])
        for K, x in sorted(tau.items(), key=lambda t: sorted(t[0])):
            log("  tau %s -> %s: %s" % (sorted(I), sorted(K), "; ".join(KH.describe(S, I, K, x))))


if __name__ == "__main__":
    ct = [sys.argv[1], int(sys.argv[2])]
    kw = dict(a.split("=") for a in sys.argv[5:] if "=" in a)
    run(ct, int(sys.argv[3]), [int(ch) for ch in sys.argv[4]], M=kw.get("M"), maxdots=int(kw.get("maxdots", 1)), npairs=int(kw.get("npairs", 2)))
