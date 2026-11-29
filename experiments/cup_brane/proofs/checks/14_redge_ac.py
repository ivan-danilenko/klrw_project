"""
14 discovery: rightward edge with an A -> C part (J = empty steps).  Find R, Y : C_L -> C_R (structured ansatz)
with  d_L R + R d_R = - u_c x_m Y,  d_L Y + Y d_R = 0,  R(empty -> {m}) = bare (ii).
(For J = empty the left block is W_L alone, F^X G_AC = u x_p * Y; c = c(m) = kL.)

    python3 14_redge_ac.py TYPE RANK RED WORD [nmove=1] [Rdots=1] [Ydots=1] [fpairs=0] [fany=0]
"""
import os, sys, time, importlib
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
O14 = importlib.import_module("14_onestack")
SV = importlib.import_module("14_solve")
KH = importlib.import_module("14_khom")
K2 = importlib.import_module("14_khom2")
log = O14.log


def run(ct, red, word, nmove=1, Rdots=1, Ydots=1):
    t0 = time.time()
    O, S, m, off_psi, zp, dz = KH.setup(ct, red, word)
    CL = O.CL()
    I0 = frozenset()
    offR = off_psi - dz if dz is not None else off_psi
    ux = S.u(O.c) * O.xm(I0) * O.eI(I0)
    offY = offR - ux.degree(check_if_homogeneous=True)
    sh = [x for I in CL for x in K2.shapes(O, I, 1, nmove)]
    shY = [x for I in CL for x in K2.shapes(O, I, 0, nmove)]        # A -> C: |K| = |I| (another strand goes down)
    R = K2.SUnknown("R", O, sh, offR, Rdots)
    Y = K2.SUnknown("Y", O, shY, offY, Ydots)
    log("word %s: R unknowns %d, Y unknowns %d [%.1fs]" % ("".join(map(str, word)), R.n, Y.n, time.time() - t0))
    sysm = SV.System([R, Y])
    def add_comm(U, tag):
        b_ = {}
        for (V, K), b in U.basis.items():
            b_.setdefault(V, []).append((K, b))
        for I in CL:
            for V, a in O.dL(I).items():
                for K, b in b_.get(V, []):
                    for i, el in enumerate(b):
                        sysm.add_var((tag, I, K), sysm.var(U, (V, K), i), a * el)
            for V, b in b_.get(I, []):
                for K, a in O.dR(V).items():
                    for i, el in enumerate(b):
                        sysm.add_var((tag, I, K), sysm.var(U, (I, V), i), el * a)
        return b_
    add_comm(R, "R")
    yb = add_comm(Y, "Y")
    # + u x_m Y in the R-equation
    for I in CL:
        uxI = S.u(O.c) * O.xm(I)
        for K, b in yb.get(I, []):
            for i, el in enumerate(b):
                sysm.add_var(("R", I, K), sysm.var(Y, (I, K), i), uxI * el)
    bare = S.term_element(I0, I0 | {m}, tuple(range(1, m + 1)))
    for i, el in enumerate(R.basis.get((I0, I0 | {m}), [])):
        if el == bare:
            sysm.eqs[sysm._key(("norm",), 0)][sysm.var(R, (I0, I0 | {m}), i)] += 1
    sysm.eqs[sysm._key(("norm",), 0)][-1] += -1
    x, A, bb = sysm.solve()
    log("  solvable: %s [%.1fs]" % (x is not None, time.time() - t0))
    if x is not None:
        x = SV.sparsify(sysm, A, bb, x)
        for nm, U in (("Y", Y), ("R", R)):
            mp = sysm.assemble(U, x)
            log("  %s: %d components" % (nm, len(mp)))
            for (I, K), el in sorted(mp.items(), key=lambda t: (len(t[0][0]), sorted(t[0][0]), sorted(t[0][1])))[:40]:
                log("    %s %s -> %s:" % (nm, sorted(I), sorted(K)), "; ".join(KH.describe(S, I, K, el)))


if __name__ == "__main__":
    kw = dict(a.split("=") for a in sys.argv[5:] if "=" in a)
    K2.FPAIRS = int(kw.get("fpairs", 0))
    K2.FANY = kw.get("fany", "0") == "1"
    run([sys.argv[1], int(sys.argv[2])], int(sys.argv[3]), [int(ch) for ch in sys.argv[4]], nmove=int(kw.get("nmove", 1)),
        Rdots=int(kw.get("Rdots", 1)), Ydots=int(kw.get("Ydots", 1)))
