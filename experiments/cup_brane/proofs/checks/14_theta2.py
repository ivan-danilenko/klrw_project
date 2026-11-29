"""
14 discovery: with R from 14_khom (complete ansatz), is   M R F + [d_L, H] = s M e x_m   solvable (complete
ansatz for H) for a parameter monomial M?

    python3 14_theta2.py TYPE RANK RED WORD M1 M2 ...
"""
import os, sys, time, importlib
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
O14 = importlib.import_module("14_onestack")
SV = importlib.import_module("14_solve")
KH = importlib.import_module("14_khom")
MU = importlib.import_module("14_mu")
TH = importlib.import_module("14_theta")
log = O14.log


def run(ct, red, word, Ms):
    O, km, Rm = KH.run(ct, red, word, sparse=True)
    S = O.S
    D = S.D
    R = TH.maps_from(O, Rm)
    CL = O.CL()
    I0 = frozenset()
    e = MU.leading(O, I0)
    comps = [(I, K) for I in CL for K in CL if len(K) == len(I) + 1]
    for Ms_ in Ms:
        M = D(Ms_)
        for s in (1, -1):
            off = (M * O.compose(R, O.F, I0)[I0]).degree(check_if_homogeneous=True)
            H = SV.Unknown("H", S, comps, off)
            sysm = SV.System([H])
            for I in CL:
                for K, x in O.compose(R, O.F, I).items():
                    sysm.add_known((I, K), M * x)
                sysm.add_known((I, I), -s * M * e * O.xm(I) * O.eI(I))
                for V, a in O.dL(I).items():
                    for (V2, K), b in H.basis.items():
                        if V2 == V:
                            for i, el in enumerate(b):
                                sysm.add_var((I, K), sysm.var(H, (V, K), i), a * el)
                for (I2, V), b in H.basis.items():
                    if I2 == I:
                        for K, a in O.dL(V).items():
                            for i, el in enumerate(b):
                                sysm.add_var((I, K), sysm.var(H, (I, V), i), el * a)
            x, A, bb = sysm.solve()
            log("  M = %s, sign %+d: H unknowns %d, solvable %s" % (M, s, H.n, x is not None))


if __name__ == "__main__":
    run([sys.argv[1], int(sys.argv[2])], int(sys.argv[3]), [int(ch) for ch in sys.argv[4]], sys.argv[5:])
