"""
09 §6: higher gluing components.

    sage -python 09_higher.py CASE [--solve]

For every pair of envelopes S_k -> S_m (k > m in the gluing order):
  * Massey equation: the component g_km of the dump satisfies  d g_km + g_km d = - sum_l g_kl g_lm
    (l strictly between m and k in the gluing order) -- checked;
  * with --solve: dimension of the space of anti-chain maps S_k -> S_m in the degree of a component
    of D (complete polynomial ansatz) and of the null-homotopic ones (d h - h d); their difference
    is the freedom of g_km modulo homotopy once the lower components are fixed;
  * poset description of the terms of g_km (state changes of the moving elements).
"""
import sys, os, importlib, time
from collections import Counter
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
L = importlib.import_module("09_lib")
from sage.all import QQ, matrix, vector  # noqa


def hom_dims(B, k, m):
    Sk, Sm = B.by_env[k], B.by_env[m]
    dk, dm = B.env_d(k), B.env_d(m)
    sysM = L.MapSystem(B, Sk, Sm, dk, dm, hshift=B.dd)
    if not sysM.vars:
        return 0, 0, 0
    M = sysM.matrix()
    ker = M.right_kernel_matrix().nrows()
    sysH, imgs = L._hom_images(B, Sk, Sm, dk, dm, B.G.zero(), hshift=B.dd + 1)
    vecs = []
    for im in imgs:
        vec, miss = sysM.vector_of(im)
        assert not miss
        vecs.append(vec)
    r = matrix(QQ, vecs).rank() if vecs else 0
    return len(sysM.vars), ker, r


def describe(B, k, m):
    g = B.component(k, m)
    moved = B.ideal[k] - B.ideal[m]
    shapes = Counter()
    for v, row in g.items():
        for w, x in row.items():
            for sigma, word, coeff in B.terms(v, w, x):
                d = B.describe_term(v, w, sigma)
                mono = " ".join(str(f) for f, e in coeff.factor()) if False else str(coeff)
                shapes[d] += 1
    return moved, shapes


if __name__ == "__main__":
    case = sys.argv[1]
    solve = "--solve" in sys.argv
    only = [tuple(map(int, a.split(","))) for a in sys.argv[2:] if "," in a]
    B = L.Brane(case)
    n = len(B.ideal)
    for k in range(n):
        for m in range(k):
            if only and (k, m) not in only:
                continue
            g = B.component(k, m)
            mid = [l for l in range(m + 1, k)]
            rhs = B.add(*[B.compose(B.component(k, l), B.component(l, m)) for l in mid]) if mid else {}
            lhs = B.add(B.compose(B.env_d(k), g), B.compose(g, B.env_d(m)))
            massey = B.is_zero(B.add(lhs, rhs))
            nterms = sum(len(list(x)) for r in g.values() for x in r.values())
            comparable = B.ideal[m] < B.ideal[k]
            line = "S_%d -> S_%d  |J_k - J_m| = %s  moved %s  comparable %s  terms %d  Massey eq. %s" % (
                k, m, len(B.ideal[k] - B.ideal[m]) if comparable else "-", sorted(B.ideal[k] - B.ideal[m]),
                comparable, nterms, massey)
            if solve:
                t = time.time()
                N, ch, nh = hom_dims(B, k, m)
                line += "  | ansatz %d, anti-chain maps %d, null-homotopic %d, H = %d [%.1fs]" % (N, ch, nh, ch - nh, time.time() - t)
            print(line, flush=True)
