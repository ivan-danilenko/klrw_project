"""
14 discovery: the dot-homotopy half of the one-stack Y problem, in a structured ansatz.
Given R (Psi-gauge, from 14_khom2), find H : C_L -> C_L with

    M * R F + d_L H + H d_L = s * M * e * x_m           (s = +-1, M a parameter monomial)

Ansatz for H: I -> K (|K| = |I| + 1), strand bijection = a product of disjoint transpositions of
same-coloured slots (any colour; label exchanges), K differs from I only in one raised slot q and in the
slots of the exchanged pairs; klrw basis braid; monomials with at most `maxdots` dots.

    python3 14_hsolve.py TYPE RANK RED WORD [M=monomial] [maxdots=1] [npairs=2] [sign=-1]
"""
import os
import sys
import time
import itertools
import importlib

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
L6 = importlib.import_module("06_lib")
O14 = importlib.import_module("14_onestack")
SV = importlib.import_module("14_solve")
KH = importlib.import_module("14_khom")
K2 = importlib.import_module("14_khom2")
MU = importlib.import_module("14_mu")
TH = importlib.import_module("14_theta")
log = O14.log


def involutions(S, npairs):
    """lists of disjoint same-colour transpositions (a, b), at most npairs"""
    m = S.m
    prs = [(a, b) for a in range(1, m + 1) for b in range(a + 1, m + 1) if S.col(a) == S.col(b)]
    out = [()]
    for r in range(1, npairs + 1):
        for comb in itertools.combinations(prs, r):
            used = [x for p in comb for x in p]
            if len(set(used)) == len(used):
                out.append(comb)
    return out


def hshapes(O, I, invs):
    S, m = O.S, O.m
    out = []
    for inv in invs:
        sig = list(range(1, m + 1))
        ex = set()
        for a, b in inv:
            sig[a - 1], sig[b - 1] = b, a
            ex |= {a, b}
        exl = sorted(ex)
        for q in [None] + [s for s in range(1, m + 1) if s not in ex]:
            base = set(I) - ex
            if q is not None:
                if q in I:
                    continue
                base |= {q}
            for st in itertools.product((0, 1), repeat=len(exl)):
                K = frozenset(base | {s for s, e in zip(exl, st) if e})
                if len(K) != len(I) + 1 or m in K:
                    continue
                out.append((I, K, tuple(sig)))
    return out


def run(ct, red, word, M=None, maxdots=1, npairs=2, sign=-1, quick=False):
    t0 = time.time()
    res = K2.run(ct, red, word)
    O, km, Rm = res
    S = O.S
    D = S.D
    R = TH.maps_from(O, Rm)
    Mm = D(M) if M else D.one()
    I0 = frozenset()
    e = MU.leading(O, I0)
    CL = O.CL()
    RF0 = O.compose(R, O.F, I0)[I0]
    off = (Mm * RF0).degree(check_if_homogeneous=True)
    invs = involutions(S, npairs)
    sh = [x for I in CL for x in hshapes(O, I, invs)]
    H = K2.SUnknown("H", O, sh, off, maxdots)
    log("H ansatz: %d shapes, %d unknowns, multiplier %s [%.1fs]" % (len(sh), H.n, Mm, time.time() - t0))
    hb = {}
    for (V, K), b in H.basis.items():
        hb.setdefault(V, []).append((K, b))
    sysm = SV.System([H])
    for I in CL:
        for K, x in O.compose(R, O.F, I).items():
            sysm.add_known((I, K), Mm * x)
        sysm.add_known((I, I), -sign * Mm * e * O.xm(I) * O.eI(I))
        for V, a in O.dL(I).items():
            for K, b in hb.get(V, []):
                for i, el in enumerate(b):
                    sysm.add_var((I, K), sysm.var(H, (V, K), i), a * el)
        for V, b in hb.get(I, []):
            for K, a in O.dL(V).items():
                for i, el in enumerate(b):
                    sysm.add_var((I, K), sysm.var(H, (I, V), i), el * a)
    x, A, bb = sysm.solve()
    log("  equations %d, solvable: %s [%.1fs]" % (len(sysm.keys), x is not None, time.time() - t0))
    if x is None:
        return O, None
    if quick:
        Hm = sysm.assemble(H, x)
        from collections import Counter
        cnt = Counter()
        for (I, K), el in Hm.items():
            for dsc in KH.describe(S, I, K, el):
                shape = dsc.split("[", 1)[1].rstrip("]")
                cnt["%d moved/exchanged labels" % len(shape.split())] += 1
        log("  (quick: no kernel, no sparsification) support of one solution: %d components, %s" % (len(Hm), dict(cnt)))
        return O, Hm
    log("  kernel dim %d" % A.right_kernel_matrix().nrows())
    x = SV.sparsify(sysm, A, bb, x)
    Hm = sysm.assemble(H, x)
    log("  H: %d components" % len(Hm))
    for (I, K), el in sorted(Hm.items(), key=lambda t: (len(t[0][0]), sorted(t[0][0]), sorted(t[0][1]))):
        log("    H %s -> %s:" % (sorted(I), sorted(K)), "; ".join(KH.describe(S, I, K, el)))
    return O, Hm


if __name__ == "__main__":
    ct = [sys.argv[1], int(sys.argv[2])]
    red = int(sys.argv[3])
    word = [int(ch) for ch in sys.argv[4]]
    kw = dict(a.split("=") for a in sys.argv[5:] if "=" in a)
    run(ct, red, word, M=kw.get("M"), maxdots=int(kw.get("maxdots", 1)), npairs=int(kw.get("npairs", 2)), sign=int(kw.get("sign", -1)),
        quick=kw.get("quick", "0") == "1")
