"""
14 discovery: the rightward renormalisation of one stack (09 Def. 8.1 / Conjecture R, one-stack form):

    Psi = zeta' R + d_L k - k d_R          (Psi : C_L -> C_R the rightward natural move of the last slot m,
                                             zeta' = prod_{a in Same} (x_m - x_a) at the source)

solved in the complete homogeneous ansatz for (R, k); prints the dimension data and a sparse k.

    python3 14_khom.py TYPE RANK RED WORD [--sparse] [--rcomp identity|all]
"""
import os
import sys
import time
import importlib
from collections import defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
L6 = importlib.import_module("06_lib")
O14 = importlib.import_module("14_onestack")
SV = importlib.import_module("14_solve")
log = O14.log


def describe(S, I, K, el):
    """list of strings: coefficient and strand bijection by slots"""
    out = []
    lab = list(S.labels(I))
    for b, cf in el:
        l2 = list(lab)
        for letter in b.word():
            l2[letter - 1], l2[letter] = l2[letter], l2[letter - 1]
        tl = S.labels(K)
        sig = {a: t for a, t in zip(l2, tl) if a != "W"}
        mv = []
        for s in range(1, S.m + 1):
            st0 = "u" if s in I else "d"
            st1 = "u" if sig[s] in K else "d"
            if sig[s] != s or st0 != st1:
                mv.append("%d:%s>%s%s" % (s, st0, st1, "" if sig[s] == s else "(%d)" % sig[s]))
        out.append("%s  [%s]" % (cf, " ".join(mv)))
    return out


def setup(ct, red, word):
    O = O14.OneStack(ct, red, word)
    S = O.S
    m = O.m
    I0 = frozenset()
    psi0 = O.Psi(I0)[I0 | {m}]
    off_psi = psi0.degree(check_if_homogeneous=True) - (S.deg(I0) - S.deg(I0 | {m}))
    zp = (-1) ** len(O.same)
    dz = (O.zeta(I0) * O.eI(I0)).degree(check_if_homogeneous=True) if O.same else None
    return O, S, m, off_psi, zp, dz


def run(ct, red, word, sparse=True):
    t0 = time.time()
    O, S, m, off_psi, zp, dz = setup(ct, red, word)
    CL, CR = O.CL(), O.CR()
    compsR = [(I, K) for I in CL for K in CR if len(K) == len(I) + 1]
    compsk = [(I, K) for I in CL for K in CR if len(K) == len(I) + 2]
    offR = off_psi - dz if dz is not None else off_psi
    R = SV.Unknown("R", S, compsR, offR)
    k = SV.Unknown("k", S, compsk, off_psi)
    log("word %s red %d: Same=%s, unknowns R %d, k %d [%.1fs]" % ("".join(map(str, word)), red, O.same, R.n, k.n, time.time() - t0))
    sysm = SV.System([R, k])
    for I in CL:
        zpI = zp * O.zeta(I)
        for K, x in O.Psi(I).items():
            sysm.add_known((I, K), x)
        for (I2, K), b in R.basis.items():
            if I2 != I:
                continue
            for i, el in enumerate(b):
                sysm.add_var((I, K), sysm.var(R, (I, K), i), zpI * el, -1)
        # - d_L k
        for V, a in O.dL(I).items():
            for (V2, K), b in k.basis.items():
                if V2 != V:
                    continue
                for i, el in enumerate(b):
                    sysm.add_var((I, K), sysm.var(k, (V, K), i), a * el, -1)
        # + k d_R
        for (I2, V), b in k.basis.items():
            if I2 != I:
                continue
            for K, a in O.dR(V).items():
                for i, el in enumerate(b):
                    sysm.add_var((I, K), sysm.var(k, (I, V), i), el * a, +1)
    x, A, bb = sysm.solve()
    log("  equations %d, solvable: %s [%.1fs]" % (len(sysm.keys), x is not None, time.time() - t0))
    if x is None:
        return None
    ker = A.right_kernel_matrix()
    log("  kernel dim %d" % ker.nrows())
    if sparse:
        x = SV.sparsify(sysm, A, bb, x)
    km = sysm.assemble(k, x)
    Rm = sysm.assemble(R, x)
    log("  k: %d components" % len(km))
    for (I, K), el in sorted(km.items(), key=lambda t: (len(t[0][0]), sorted(t[0][0]), sorted(t[0][1]))):
        log("    k %s -> %s:" % (sorted(I), sorted(K)), "; ".join(describe(S, I, K, el)))
    log("  R: %d components" % len(Rm))
    for (I, K), el in sorted(Rm.items(), key=lambda t: (len(t[0][0]), sorted(t[0][0]), sorted(t[0][1]))):
        log("    R %s -> %s:" % (sorted(I), sorted(K)), "; ".join(describe(S, I, K, el)))
    return O, km, Rm


if __name__ == "__main__":
    ct = [sys.argv[1], int(sys.argv[2])]
    red = int(sys.argv[3])
    word = [int(ch) for ch in sys.argv[4]]
    run(ct, red, word, sparse="--dense" not in sys.argv)
