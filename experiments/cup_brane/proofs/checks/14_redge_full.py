"""
14 discovery: complete homogeneous ansatz for an anti-chain R : C_L -> C_R in the degree of Psi/zeta' with the
bare (ii) braid at the empty vertex having coefficient M (default 1).

    python3 14_redge_full.py TYPE RANK RED WORD [M=...]
"""
import os, sys, time, importlib
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
O14 = importlib.import_module("14_onestack")
SV = importlib.import_module("14_solve")
KH = importlib.import_module("14_khom")
log = O14.log


def run(ct, red, word, M=None):
    t0 = time.time()
    O, S, m, off_psi, zp, dz = KH.setup(ct, red, word)
    Mm = S.D(M) if M else S.D.one()
    I0 = frozenset()
    offR = off_psi - dz + (Mm * O.eI(I0)).degree(check_if_homogeneous=True)
    CL, CR = O.CL(), O.CR()
    comps = [(I, K) for I in CL for K in CR if len(K) == len(I) + 1]
    R = SV.Unknown("R", S, comps, offR)
    log("word %s: complete R unknowns %d [%.1fs]" % ("".join(map(str, word)), R.n, time.time() - t0))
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
    bare = Mm * S.term_element(I0, I0 | {m}, tuple(range(1, m + 1)))
    for i, el in enumerate(R.basis.get((I0, I0 | {m}), [])):
        if el == bare:
            sysm.eqs[sysm._key(("norm",), 0)][sysm.var(R, (I0, I0 | {m}), i)] += 1
    sysm.eqs[sysm._key(("norm",), 0)][-1] += -1
    x, A, bb = sysm.solve()
    log("  anti-chain R with bare (ii) coefficient %s at the empty vertex: %s [%.1fs]" % (Mm, x is not None, time.time() - t0))


if __name__ == "__main__":
    kw = dict(a.split("=") for a in sys.argv[5:] if "=" in a)
    run([sys.argv[1], int(sys.argv[2])], int(sys.argv[3]), [int(ch) for ch in sys.argv[4]], M=kw.get("M"))
