"""
14 discovery: given R (from 14_khom: Psi = zeta' R + d k - k d), test the Y-side property
    R F + d_L H + H d_L = s * (e x_m + c_0)     on C_L
for H in the complete ansatz (s = sign, e = x_m-leading coefficient, c_0 an unknown central linear term),
and the exact identity  zeta zeta' R F = P - [d_L, Psi h + zeta k F].

    python3 14_theta.py TYPE RANK RED WORD
"""
import os, sys, time, importlib
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
O14 = importlib.import_module("14_onestack")
SV = importlib.import_module("14_solve")
KH = importlib.import_module("14_khom")
MU = importlib.import_module("14_mu")
log = O14.log


def maps_from(Om, comp):
    def f(I):
        return {K: x for (I2, K), x in comp.items() if I2 == I}
    return f


def run(ct, red, word):
    O, km, Rm = KH.run(ct, red, word, sparse=True)
    S = O.S
    D = S.D
    k = maps_from(O, km)
    R = maps_from(O, Rm)
    zp = (-1) ** len(O.same)
    # exact identity check
    bad = 0
    for I in O.CL():
        RF = O.compose(R, O.F, I)
        lhs = {K: zp * O.zeta(I) ** 2 * x for K, x in RF.items()}
        PsiH = lambda V: O.compose(O.Psi, O.h, V)
        kF = lambda V: {K: O.zeta(V) * x for K, x in O.compose(k, O.F, V).items()}
        s = lambda V: O.add(PsiH(V), kF(V))
        comm = O.add(O.compose(O.dL, s, I), O.compose(s, O.dL, I))
        rhs = O.add({I: O.P(I) * O.eI(I)}, comm, coeffs=[1, -1])
        if O.add(lhs, rhs, coeffs=[1, -1]):
            bad += 1
    log("exact identity zeta zeta' R F = P - [d, Psi h + zeta k F]: %d bad of %d" % (bad, len(O.CL())))
    # Theta property with free c_0 and sign
    CL = O.CL()
    I0 = frozenset()
    e = MU.leading(O, I0)
    comps = [(I, K) for I in CL for K in CL if len(K) == len(I) + 1]
    RF0 = O.compose(R, O.F, I0)[I0]
    off = RF0.degree(check_if_homogeneous=True)
    H = SV.Unknown("H", S, comps, off)
    G = S.KLRW.grading_group
    target = D.element_degree(e * O.xm(I0), G)
    lab0 = S.labels(I0)
    cands = []
    for c in sorted(set(S.word)):
        pos = [i + 1 for i, x in enumerate(lab0) if x != "W" and S.col(x) == c]
        for grp in ([pos[0]], pos[1:]) if c == O.c else (pos,):
            if not grp:
                continue
            p1 = sum(S.dotvar(lab0, q) for q in grp)
            dp = D.element_degree(S.dotvar(lab0, grp[0]), G)
            for mon in S.monomials_of_degree(target - dp):
                if any(str(v).startswith("x_") for v in mon.variables()):
                    continue
                cands.append(mon * p1)
    log("  H unknowns %d, central candidates %s" % (H.n, cands))
    sysm = SV.System([H])
    n0 = sysm.nvars
    sysm.nvars += len(cands)
    for I in CL:
        for K, x in O.compose(R, O.F, I).items():
            sysm.add_known((I, K), x)
        for j, g in enumerate(cands):
            sysm.add_var((I, I), n0 + j, g * O.eI(I), -1)
        for V, a in O.dL(I).items():
            for (V2, K), b in H.basis.items():
                if V2 != V:
                    continue
                for i, el in enumerate(b):
                    sysm.add_var((I, K), sysm.var(H, (V, K), i), a * el)
        for (I2, V), b in H.basis.items():
            if I2 != I:
                continue
            for K, a in O.dL(V).items():
                for i, el in enumerate(b):
                    sysm.add_var((I, K), sysm.var(H, (I, V), i), el * a)
    x, A, bb = sysm.solve()
    log("  R F ~ central linear: solvable %s" % (x is not None))
    if x is not None:
        ker = A.right_kernel_matrix()
        log("  kernel dim %d, touching the central part: %d" % (ker.nrows(), sum(1 for r in ker.rows() if any(r[n0 + j] for j in range(len(cands))))))
        log("  R F ~", sum(x[n0 + j] * g for j, g in enumerate(cands)), "   (e x_m =", e * O.xm(I0), ")")
        for r in ker.rows():
            if any(r[n0 + j] for j in range(len(cands))):
                log("   null-homotopic central:", sum(r[n0 + j] * g for j, g in enumerate(cands)))


if __name__ == "__main__":
    run([sys.argv[1], int(sys.argv[2])], int(sys.argv[3]), [int(ch) for ch in sys.argv[4]])
