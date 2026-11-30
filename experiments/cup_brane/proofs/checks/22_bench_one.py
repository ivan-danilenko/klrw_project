"""
22 -- Round 2 benchmark: is a KLRW algebra with all parameters set to 1 (klrw's default_vertex_parameter = 1,
default_edge_parameter = 1: only the dots remain as variables) a faster and EQUAL way to compute the parameter-1
coordinates of the column products psi_b * d_m(U2 -> w) of the lift?

    sage -python 22_bench_one.py TYPE RANK NODE [NSAMPLE]

For NSAMPLE random (vertex U of S_1, target U2 of S_0, basis braid b of e(s_U) A e(s_U2)) the product is computed
(a) in the pipeline's algebra (all scalings, polynomial parameters) and evaluated at parameters 1 (20_modmaps.Space.coords),
(b) in the parameter-1 algebra after evaluating d_m(U2 -> w) at 1, with klrw's caches cleared before each product in both;
the coordinates must agree exactly; times are reported.
"""
import os
import sys
import time
import random
import importlib
from collections import defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
BR = importlib.import_module("22_brane")
from sage.all import QQ  # noqa: E402


def one_algebra(K):
    """the KLRW algebra of the same framed quiver with every parameter = 1"""
    from klrw.klrw_algebra import KLRWAlgebra
    qd = K.base().quiver_data
    return KLRWAlgebra(QQ, qd, vertex_scaling=True, edge_scaling=True, dot_scaling=True, invertible_parameters=False,
                       warnings=True, default_vertex_parameter=1, default_edge_parameter=1)


class ToOne:
    """element of K -> element of K1 (parameters evaluated at 1)"""

    def __init__(self, K, K1):
        self.K, self.K1 = K, K1
        names = list(K.base().variable_names())
        names1 = list(K1.base().variable_names())
        self.pos = [names1.index(nm) if nm in names1 else None for nm in names]
        assert all(nm.startswith("x_") for nm in names1), names1
        self.n1 = len(names1)
        self.Br1 = K1.KLRWBraid

    def __call__(self, x):
        D1 = self.K1.base()
        acc = defaultdict(lambda: D1.zero())
        for b, cf in x:
            for e, c in cf.iterator_exp_coeff():
                e1 = [0] * self.n1
                for i, a in enumerate(e):
                    if a and self.pos[i] is not None:
                        e1[self.pos[i]] = a
                acc[b] += QQ(c) * D1.monomial(*e1)
        out = self.K1.zero()
        for b, c in acc.items():
            if not c.is_zero():
                b1 = self.Br1._element_constructor_(b.right_state(), tuple(b.word()))
                out += self.K1.term(b1, c)
        return out


def coords1(x):
    out = defaultdict(lambda: QQ(0))
    for b, cf in x:
        for e, c in cf.iterator_exp_coeff():
            out[(tuple(b.word()), tuple(e))] += QQ(c)
    return {k: v for k, v in out.items() if v}


def clear(K):
    K.product_on_basis.clear_cache()
    K.right_base_action._act_on_bases_.clear_cache()


def main(argv):
    t, rank, node = argv[0], int(argv[1]), int(argv[2])
    ns = int(argv[3]) if len(argv) > 3 else 60
    B = BR.Brane(t, rank, node)
    K = B.K
    K1 = one_algebra(K)
    conv = ToOne(K, K1)
    print("K1 dot algebra variables:", K1.base().variable_names())
    rng = random.Random(7)
    S1, S0 = B.env[1], B.env[0]
    jobs = []
    verts = list(S1.vertices())
    while len(jobs) < ns:
        U = rng.choice(verts)
        if len(U) < 2:
            continue
        U2s = [V for V in S0.vertices() if len(V) == len(U)]
        U2 = rng.choice(U2s)
        bs = B.sp.braids(S1.state(U), S0.state(U2))
        if not bs or not S0.d(U2):
            continue
        jobs.append((U, U2, rng.choice(bs)))
    ta = tb = 0.0
    bad = 0
    nterms = 0
    for U, U2, b in jobs:
        dU2 = S0.d(U2)
        clear(K)
        t0 = time.time()
        pb = K.monomial(b)
        ca = {}
        for w, y in dU2.items():
            for kk, v in B.sp.coords(pb * y).items():
                ca[(w, kk)] = v
        ta += time.time() - t0
        d1 = {w: conv(y) for w, y in dU2.items()}        # (precomputed once per U2 in a real run)
        clear(K1)
        t0 = time.time()
        b1 = K1.KLRWBraid._element_constructor_(b.right_state(), tuple(b.word()))
        pb1 = K1.monomial(b1)
        cb = {}
        for w, y in d1.items():
            for kk, v in coords1(pb1 * y).items():
                cb[(w, kk)] = v
        tb += time.time() - t0
        # compare: dot exponents in the same variable order?
        na = {(w, (wd, e)): v for (w, (wd, e)), v in ca.items()}
        if na != cb:
            bad += 1
        nterms += len(ca)
    print("%d products (U, U2, b): pipeline algebra %.2f s, parameter-1 algebra %.2f s (ratio %.2f); %d coordinates; "
          "mismatches %d" % (len(jobs), ta, tb, ta / max(tb, 1e-9), nterms, bad))


if __name__ == "__main__":
    main(sys.argv[1:])
