"""
16 -- discovery only: the correction X to Rule D (16_rules.OneTwin.Hdiv) such that R F + [d_L, H_div + X] = Q on C_L,
in a structured ansatz: components I -> K (|K| = |I| + 1, I, K in C_L), bijections that are products of disjoint
transpositions of twin pairs of the word (including (a m)), all monomials of the degree (06_lib basis).
Prints a sparsified solution by move pattern.

    python3 16_fitcorr.py TYPE RANK RED WORD
"""
import os
import sys
import time
import itertools
import importlib
from collections import defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
T = importlib.import_module("16_lib")
RU = importlib.import_module("16_rules")
SV = importlib.import_module("14_solve")
KH = importlib.import_module("14_khom")
log = T.log


def twin_pairs(word):
    out = []
    for b in range(1, len(word) + 1):
        for y in range(b - 1, 0, -1):
            if word[y - 1] == word[b - 1]:
                out.append((y, b))
                break
    return out


def bijection_of(S, I, K, braid):
    lab = list(S.labels(I))
    for letter in braid.word():
        lab[letter - 1], lab[letter] = lab[letter], lab[letter - 1]
    tl = S.labels(K)
    return {x: t for x, t in zip(lab, tl) if x != "W"}


def run(ct, red, word, extra_dots=True, side="Y"):
    t0 = time.time()
    W = RU.OneTwin(ct, red, word) if side == "Y" else RU.OneTwinX(ct, red, word)
    V = (lambda: W.O.CL()) if side == "Y" else (lambda: W.O.CR())
    dV = W.O.dL if side == "Y" else W.O.dR
    O, S = W.O, W.O.S
    pairs = twin_pairs(word)
    allowed = set()
    for k in range(0, len(pairs) + 1):
        for sub in itertools.combinations(pairs, k):
            sl = [x for p in sub for x in p]
            if len(set(sl)) != len(sl):
                continue
            sig = {s: s for s in range(1, len(word) + 1)}
            for (y, b) in sub:
                sig[y], sig[b] = b, y
            allowed.add(tuple(sorted(sig.items())))
    I0 = frozenset() if side == "Y" else frozenset({W.m})
    # degree of H: that of the first term at the base source
    d1 = W.Hdiv(I0)
    el = next(iter(d1.values()))
    offH = el.degree(check_if_homogeneous=True) - (S.deg(I0) - S.deg(next(iter(d1))))
    comps = [(I, K) for I in V() for K in V() if len(K) == len(I) + 1]

    def restrict(I, K, x):
        (b, f), = list(x)
        sig = bijection_of(S, I, K, b)
        return tuple(sorted(sig.items())) in allowed

    X = SV.Unknown("X", S, comps, offH, restrict=restrict)
    log("word %s: a=%d z=%d z'=%d pairs %s; unknowns %d [%.1fs]" % ("".join(map(str, word)), W.a, W.z, W.zp, pairs, X.n, time.time() - t0))
    sysm = SV.System([X])
    for I in V():
        RF = T.compose(W.R, O.F, I, O.zero) if side == "Y" else T.compose(O.F, W.R, I, O.zero)
        known = T.addrows(RF, T.compose(dV, W.Hdiv, I, O.zero), T.compose(W.Hdiv, dV, I, O.zero),
                          {I: W.Q(I) * O.eI(I)}, coeffs=[1, 1, 1, -1])
        for K, x in known.items():
            sysm.add_known((I, K), x)
        # d_L X
        for Vv, a in dV(I).items():
            for (V2, K), bl in X.basis.items():
                if V2 != Vv:
                    continue
                for i, b in enumerate(bl):
                    sysm.add_var((I, K), sysm.var(X, (Vv, K), i), a * b)
        # X d_L
        for (I2, Vv), bl in X.basis.items():
            if I2 != I:
                continue
            for K, a in dV(Vv).items():
                for i, b in enumerate(bl):
                    sysm.add_var((I, K), sysm.var(X, (I, Vv), i), b * a)
    x, A, bb = sysm.solve()
    log("  equations %d, solvable: %s [%.1fs]" % (len(sysm.keys), x is not None, time.time() - t0))
    if x is None:
        return None
    ker = A.right_kernel_matrix()
    log("  kernel dim %d" % ker.nrows())
    x = SV.sparsify(sysm, A, bb, x)
    Xm = sysm.assemble(X, x)
    n = 0
    for (I, K), el in sorted(Xm.items(), key=lambda t: (len(t[0][0]), sorted(t[0][0]), sorted(t[0][1]))):
        for line in KH.describe(S, I, K, el):
            log("    X %s -> %s : %s" % (sorted(I), sorted(K), line))
            n += 1
    log("  %d terms" % n)
    return Xm


if __name__ == "__main__":
    ct = [sys.argv[1], int(sys.argv[2])]
    run(ct, int(sys.argv[3]), [int(ch) for ch in sys.argv[4]], side=sys.argv[5] if len(sys.argv) > 5 else "Y")
