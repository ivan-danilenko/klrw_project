"""
14 discovery: the bare rightward move R0 (klrw basis braid of the identity bijection, C_L -> C_R, coefficient 1):
is it an anti-chain map?  Is  R0 F ~ s (e x_m + c_0)  (complete ansatz for H, free central linear c_0)?

    python3 14_bare.py TYPE RANK RED WORD
"""
import os, sys, importlib
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
O14 = importlib.import_module("14_onestack")
SV = importlib.import_module("14_solve")
MU = importlib.import_module("14_mu")
log = O14.log


def bareR(O):
    S = O.S
    def R(I):
        J = I | {O.m}
        return {J: S.term_element(I, J, tuple(range(1, S.m + 1)))}
    return R


def run(ct, red, word):
    O = O14.OneStack(ct, red, word)
    S, D = O.S, O.S.D
    R = bareR(O)
    bad = sum(1 for I in O.CL() if O.add(O.compose(O.dL, R, I), O.compose(R, O.dR, I)))
    log("word %s: bare R anti-chain defects at %d of %d sources" % ("".join(map(str, word)), bad, len(O.CL())))
    CL = O.CL()
    I0 = frozenset()
    e = MU.leading(O, I0)
    comps = [(I, K) for I in CL for K in CL if len(K) == len(I) + 1]
    off = O.compose(R, O.F, I0)[I0].degree(check_if_homogeneous=True)
    H = SV.Unknown("H", S, comps, off)
    G = S.KLRW.grading_group
    target = D.element_degree(e * O.xm(I0), G)
    lab0 = S.labels(I0)
    cands = []
    for c in sorted(set(S.word)):
        pos = [i + 1 for i, x in enumerate(lab0) if x != "W" and S.col(x) == c]
        for grp in (([pos[0]], pos[1:]) if c == O.c else (pos,)):
            if not grp:
                continue
            p1 = sum(S.dotvar(lab0, q) for q in grp)
            dp = D.element_degree(S.dotvar(lab0, grp[0]), G)
            for mon in S.monomials_of_degree(target - dp):
                if not any(str(v).startswith("x_") for v in mon.variables()):
                    cands.append(mon * p1)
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
                if V2 == V:
                    for i, el in enumerate(b):
                        sysm.add_var((I, K), sysm.var(H, (V, K), i), a * el)
        for (I2, V), b in H.basis.items():
            if I2 == I:
                for K, a in O.dL(V).items():
                    for i, el in enumerate(b):
                        sysm.add_var((I, K), sysm.var(H, (I, V), i), el * a)
    x, A, bb = sysm.solve()
    log("  bare R F ~ central linear: solvable %s" % (x is not None))
    if x is not None:
        ker = A.right_kernel_matrix()
        log("  R0 F ~", sum(x[n0 + j] * g for j, g in enumerate(cands)), "  (e x_m =", e * O.xm(I0), ")")
        for r in ker.rows():
            if any(r[n0 + j] for j in range(len(cands))):
                log("   null-homotopic central:", sum(r[n0 + j] * g for j, g in enumerate(cands)))


if __name__ == "__main__":
    run([sys.argv[1], int(sys.argv[2])], int(sys.argv[3]), [int(ch) for ch in sys.argv[4]])
