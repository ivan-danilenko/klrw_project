"""
14 discovery: the dot homotopy of the one-stack Y problem.  On C_L (the last slot m a spectator at the
far left) find mu : C_L -> C_L (homological degree +1) with

    d_L mu + mu d_L = P - s * e * x_m * zeta^2          (P = labelled bigon of m, e its x_m-leading coefficient)

(s = +1: zeta^2 is monic in x_m up to sign; e x_m zeta^2 has the same x_m-leading term as P).
Complete homogeneous ansatz; prints dimension data and a sparse mu.

    python3 14_mu.py TYPE RANK RED WORD
"""
import os
import sys
import time
import importlib

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
O14 = importlib.import_module("14_onestack")
SV = importlib.import_module("14_solve")
KH = importlib.import_module("14_khom")
log = O14.log


def leading(O, I):
    """e such that P - e x_m zeta^2 has x_m-degree < deg_{x_m} P"""
    S = O.S
    xm = O.xm(I)
    P = O.P(I)
    z2 = O.zeta(I) ** 2
    dP = P.degree(xm)
    lcP = P.coefficient({xm: dP})
    lcz = z2.coefficient({xm: z2.degree(xm)}) if O.same else S.D.one()
    return lcP / lcz


def run(ct, red, word, sparse=True, mult=None):
    t0 = time.time()
    O = O14.OneStack(ct, red, word)
    S = O.S
    CL = O.CL()
    comps = [(I, K) for I in CL for K in CL if len(K) == len(I) + 1]
    I0 = frozenset()
    M = S.D(mult) if mult else S.D.one()
    rhs0 = M * O.P(I0) * O.eI(I0)
    off = rhs0.degree(check_if_homogeneous=True)       # degree of a map C_L -> C_L of hdeg 0 at the empty vertex
    mu = SV.Unknown("mu", S, comps, off)
    log("word %s red %d, multiplier %s: unknowns mu %d [%.1fs]" % ("".join(map(str, word)), red, M, mu.n, time.time() - t0))
    sysm = SV.System([mu])
    e = leading(O, I0)
    log("  e =", e)
    for I in CL:
        rhs = M * (O.P(I) - e * O.xm(I) * O.zeta(I) ** 2) * O.eI(I)
        sysm.add_known((I, I), rhs, -1)
        for V, a in O.dL(I).items():
            for (V2, K), b in mu.basis.items():
                if V2 != V:
                    continue
                for i, el in enumerate(b):
                    sysm.add_var((I, K), sysm.var(mu, (V, K), i), a * el)
        for (I2, V), b in mu.basis.items():
            if I2 != I:
                continue
            for K, a in O.dL(V).items():
                for i, el in enumerate(b):
                    sysm.add_var((I, K), sysm.var(mu, (I, V), i), el * a)
    x, A, bb = sysm.solve()
    log("  equations %d, solvable: %s [%.1fs]" % (len(sysm.keys), x is not None, time.time() - t0))
    if x is None:
        return None
    log("  kernel dim %d" % A.right_kernel_matrix().nrows())
    if sparse:
        x = SV.sparsify(sysm, A, bb, x)
    mm = sysm.assemble(mu, x)
    for (I, K), el in sorted(mm.items(), key=lambda t: (len(t[0][0]), sorted(t[0][0]), sorted(t[0][1]))):
        log("    mu %s -> %s:" % (sorted(I), sorted(K)), "; ".join(KH.describe(S, I, K, el)))
    return O, mm


def run_free(ct, red, word, sparse=True):
    """as run(), but  d mu + mu d = P - zeta^2 (e x_m + c_0)  with c_0 an unknown central linear polynomial
    of the prefix (sum over colours of (parameter monomials) * (sum of the dots of that colour, m excluded))."""
    t0 = time.time()
    O = O14.OneStack(ct, red, word)
    S = O.S
    D = S.D
    CL = O.CL()
    comps = [(I, K) for I in CL for K in CL if len(K) == len(I) + 1]
    I0 = frozenset()
    rhs0 = O.P(I0) * O.eI(I0)
    off = rhs0.degree(check_if_homogeneous=True)
    mu = SV.Unknown("mu", S, comps, off)
    e = leading(O, I0)
    # candidate central linear terms: degree of e x_m
    G = S.KLRW.grading_group
    target = D.element_degree(e * O.xm(I0), G)
    cands = []
    lab0 = S.labels(I0)
    cols = sorted(set(S.word))
    for c in cols:
        pos = [i + 1 for i, x in enumerate(lab0) if x != "W" and x != O.m and S.col(x) == c]
        if not pos:
            continue
        p1 = sum(S.dotvar(lab0, q) for q in pos)
        dp = D.element_degree(S.dotvar(lab0, pos[0]), G)
        for mon in S.monomials_of_degree(target - dp):
            if any(str(v).startswith("x_") for v in mon.variables()):
                continue
            cands.append((c, mon, mon * p1))
    log("word %s red %d: unknowns mu %d, central candidates %d [%.1fs]" % ("".join(map(str, word)), red, mu.n, len(cands), time.time() - t0))
    sysm = SV.System([mu])
    nvar0 = sysm.nvars
    sysm.nvars += len(cands)
    for I in CL:
        z2 = O.zeta(I) ** 2
        rhs = (O.P(I) - e * O.xm(I) * z2) * O.eI(I)
        sysm.add_known((I, I), rhs, -1)
        for j, (c, mon, g) in enumerate(cands):
            # g is symmetric: the same polynomial at every vertex (klrw names)
            sysm.add_var((I, I), nvar0 + j, z2 * g * O.eI(I), +1)
        for V, a in O.dL(I).items():
            for (V2, K), b in mu.basis.items():
                if V2 != V:
                    continue
                for i, el in enumerate(b):
                    sysm.add_var((I, K), sysm.var(mu, (V, K), i), a * el)
        for (I2, V), b in mu.basis.items():
            if I2 != I:
                continue
            for K, a in O.dL(V).items():
                for i, el in enumerate(b):
                    sysm.add_var((I, K), sysm.var(mu, (I, V), i), el * a)
    x, A, bb = sysm.solve()
    log("  equations %d, solvable: %s [%.1fs]" % (len(sysm.keys), x is not None, time.time() - t0))
    if x is None:
        return None
    ker = A.right_kernel_matrix()
    log("  kernel dim %d; kernel rows touching c_0: %d" % (ker.nrows(), sum(1 for r in ker.rows() if any(r[nvar0 + j] for j in range(len(cands))))))
    c0 = sum(x[nvar0 + j] * g for j, (c, mon, g) in enumerate(cands))
    log("  c_0 =", c0)
    return O, x, c0


if __name__ == "__main__":
    ct = [sys.argv[1], int(sys.argv[2])]
    red = int(sys.argv[3])
    word = [int(ch) for ch in sys.argv[4]]
    if "--free" in sys.argv:
        run_free(ct, red, word)
    else:
        mults = [a.split("=")[1] for a in sys.argv if a.startswith("mult=")]
        for mm in (mults or [None]):
            run(ct, red, word, sparse="--dense" not in sys.argv, mult=mm)

