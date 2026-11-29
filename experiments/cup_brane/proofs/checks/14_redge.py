"""
14 discovery: anti-chain maps R : C_L -> C_R (structured ansatz of 14_khom2, degree of Psi / zeta') normalised by
R(empty -> {m}) = (bare identity braid) + ... ; prints whether such R exist and the dimension of the space.

    python3 14_redge.py TYPE RANK RED WORD [nmove=1] [Rdots=1]
"""
import os, sys, time, importlib
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
O14 = importlib.import_module("14_onestack")
SV = importlib.import_module("14_solve")
KH = importlib.import_module("14_khom")
K2 = importlib.import_module("14_khom2")
log = O14.log


def run(ct, red, word, nmove=1, Rdots=1, M=None):
    t0 = time.time()
    O, S, m, off_psi, zp, dz = KH.setup(ct, red, word)
    CL = O.CL()
    offR = off_psi - dz if dz is not None else off_psi
    Mm = O.S.D(M) if M else O.S.D.one()
    I00 = frozenset()
    if M:
        offR = offR + (Mm * O.eI(I00)).degree(check_if_homogeneous=True)
    R = K2.SUnknown("R", O, [x for I in CL for x in K2.shapes(O, I, 1, nmove)], offR, Rdots)
    sysm = SV.System([R])
    rb = {}
    for (V, K), b in R.basis.items():
        rb.setdefault(V, []).append((K, b))
    for I in CL:
        for V, a in O.dL(I).items():
            for K, b in rb.get(V, []):
                for i, el in enumerate(b):
                    sysm.add_var((I, K), sysm.var(R, (V, K), i), a * el)
        for V, b in rb.get(I, []):
            for K, a in O.dR(V).items():
                for i, el in enumerate(b):
                    sysm.add_var((I, K), sysm.var(R, (I, V), i), el * a)
    I0 = frozenset()
    bare = S.term_element(I0, I0 | {m}, tuple(range(1, m + 1)))
    # normalisation: coefficient of the bare braid at the empty vertex = 1
    key = ("norm",)
    for i, el in enumerate(R.basis.get((I0, I0 | {m}), [])):
        if el == Mm * bare:
            sysm.eqs[sysm._key(key, 0)][sysm.var(R, (I0, I0 | {m}), i)] += 1
    sysm.eqs[sysm._key(key, 0)][-1] += -1
    x, A, bb = sysm.solve()
    log("M = %s" % Mm)
    log("word %s: R unknowns %d, anti-chain R with (ii) = 1 at the empty vertex: %s; kernel dim %s [%.1fs]"
        % ("".join(map(str, word)), R.n, x is not None, A.right_kernel_matrix().nrows() if x is not None else "-", time.time() - t0))


if __name__ == "__main__":
    ct = [sys.argv[1], int(sys.argv[2])]
    kw = dict(a.split("=") for a in sys.argv[5:] if "=" in a)
    K2.FPAIRS = int(kw.get("fpairs", 0))
    K2.FANY = kw.get("fany", "0") == "1"
    run(ct, int(sys.argv[3]), [int(ch) for ch in sys.argv[4]], nmove=int(kw.get("nmove", 1)), Rdots=int(kw.get("Rdots", 1)), M=kw.get("M"))
