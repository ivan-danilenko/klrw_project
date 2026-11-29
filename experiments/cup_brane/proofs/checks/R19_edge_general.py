"""
R19 -- 19 Prop. 2.4 beyond (H): for an F1 word with a free linker z (any number of linkers, any inner bigon P_a), test
    zeta' (R^psi + R_1) = Psi - d_L k + k d_R,   R_1(I) = -r_c sigma_az * dP_a * [x]_{I -> I-a+z+n}  (a in I, z not in I),
    dP_a := (P_a(x_n) - P_a(x_a)) / (x_n - x_a)   (the divided difference of the inner bigon of a; = lambda under (H)),
and d_L R + R d_R = 0.  Control: R_1 with lambda-type coefficient replaced by 0.
    sage -python R19_edge_general.py TYPE RANK RED WORD
"""
import sys, os, importlib
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
RL = importlib.import_module("R19_lib")
L = RL.L


def main(ct, red, word):
    W = RL.F1Word(ct, red, word)
    S, n, a, z = W.S, W.n, W.a, W.z
    CL = W.CL()
    D = {I: W.d(I) for I in W.verts()}
    dL = lambda I: D[I] if n not in I else {}
    dR = lambda I: RL.restrict(D[I], lambda K: n in K) if n in I else {}

    def Pa_at(I, lab_slot):
        lab = S.labels(I)
        f = S.D.one()
        for l in ["W"] + list(range(1, a)):
            f *= L.qfactor(S, lab, lab_slot, l)
        return f

    def R_gen(I, with_R1=True):
        out = {I | {n}: W.beta(I, I | {n}, W.ID)}
        if with_R1 and a in I and z not in I:
            J = (I - {a}) | {z, n}
            xn, xa = W.X(I, n), W.X(I, a)
            num = Pa_at(I, n) - Pa_at(I, a)
            dPa, rem = num.quo_rem(xn - xa)
            assert rem == 0
            out[J] = -W.r * W.eps(I, a) * W.eps(I, z) * dPa * W.br(I, J, W.SW)
        return out
    kz = {I: {J: -W.r * v for J, v in W.kappa_z(I).items()} for I in CL}
    dLk = RL.compose(W, dL, lambda J: kz.get(J, {}), CL)
    kdR = RL.compose(W, lambda I: kz[I], dR, CL)
    for with_R1 in (True, False):
        Rm = {I: R_gen(I, with_R1) for I in CL}
        nb = 0
        for I in CL:
            zp_ = W.X(I, n) - W.X(I, a)
            lhs = {J: zp_ * v for J, v in Rm[I].items()}
            rhs = RL.add(W, (1, W.Psi(I)), (-1, dLk[I]), (1, kdR[I]))
            nb += bool(RL.add(W, (1, lhs), (-1, rhs)))
        ac = RL.compose(W, dL, lambda J: Rm.get(J, {}), CL)
        ac2 = RL.compose(W, lambda I: Rm[I], dR, CL)
        nac = sum(1 for I in CL if RL.add(W, (1, ac[I]), (1, ac2[I])))
        print("%s %s red %d (linkers %s, free %s, z=%d, deg P_a = %d): %s division fails at %d/%d sources, anti-chain fails at %d" % (
            "".join(map(str, word)), "".join(map(str, ct)), red, W.linkers, W.free, z, W.Pa_deg,
            "R = R^psi + R_1:" if with_R1 else "CONTROL R = R^psi:", nb, len(CL), nac))


if __name__ == "__main__":
    t, rank, red, word = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), tuple(int(ch) for ch in sys.argv[4])
    main([t, rank], red, word)
