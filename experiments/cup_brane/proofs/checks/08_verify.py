"""
08 -- independent verification of stored differentials (proofs/08_cyclic_normal_form.md, §2.4).

    sage -python 08_verify.py 08_data/FILE.json [...]

Reads ONLY the JSON (terms [src, tgt, sigma, {name: power}, coeff], klrw basis braid of sigma via
fast.braid_for, dots at the left end with klrw names) and checks, by direct multiplication in klrw:
  * d^2 = 0 exactly (on the vertices of the file; for a piece, the file's vertex set is closed);
  * every component homogeneous of degree eq_degree[J] - eq_degree[I] for klrw's OWN grading (cupbrane.Cube);
  * whether d contains dots, u, non-monotone terms; whether every tree-formula term is present with its
    coefficient (formula.Stack).
No code of the solvers is used.
"""
import os
import sys
import json
from collections import defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", ".."))
from cupbrane import make_algebra, Cube  # noqa: E402
from fast import braid_for  # noqa: E402
from formula import Stack  # noqa: E402
from sage.all import QQ  # noqa: E402


def verify(path):
    data = json.load(open(path))
    ct, red, word = data["cartan_type"], data["red"], tuple(data["word"])
    P = [(red, word)]
    K = make_algebra(ct, P)
    m = len(word)
    piece = "vertices" in data and len(data["vertices"]) < 2 ** m
    cube = Cube(K, P, build=not piece and m <= 9)
    D = K.base()
    d = defaultdict(lambda: defaultdict(lambda: K.zero()))
    dots = us = nonmon = False
    keys = {}
    for src, tgt, sg, mono, c in data["terms"]:
        I, J = frozenset(src), frozenset(tgt)
        e = D(QQ(c))
        for nm, p in mono.items():
            e *= D(nm) ** p
            dots |= nm.startswith("x_")
            us |= nm.startswith("u_")
        _, _, braid = braid_for(cube, I, J, tuple(sg))
        d[I][J] += e * K.monomial(braid)
        if any(s not in I and sg[s - 1] in J for s in range(1, m + 1)):
            nonmon = True
        if not any(nm.startswith("x_") for nm in mono):
            keys[(I, J, tuple(sg), tuple(sorted(mono.items())))] = QQ(c)
    zero = True
    nprod = 0
    for I, row in d.items():
        tot = defaultdict(lambda: K.zero())
        for J, x in row.items():
            for L, y in d.get(J, {}).items():
                tot[L] += x * y
                nprod += 1
        if any(not v.is_zero() for v in tot.values()):
            zero = False
    hom = None
    if not piece and m <= 9:
        hom = True
        for I, row in d.items():
            for J, x in row.items():
                if x.is_zero():
                    continue
                eI = tuple(1 if s + 1 in I else 0 for s in range(m))
                eJ = tuple(1 if s + 1 in J else 0 for s in range(m))
                if x.degree(check_if_homogeneous=True) != cube.eq_degree[eJ] - cube.eq_degree[eI]:
                    hom = False
    st = Stack(ct, word)
    srcs = set(frozenset(v) for v in data["vertices"]) if piece else None
    tree_ok = True
    ntree = 0
    import itertools
    verts = srcs if piece else [frozenset(c) for k in range(1, m + 1) for c in itertools.combinations(range(1, m + 1), k)]
    for I in verts:
        for J, sg, mono, sign in st.terms_from(I):
            ntree += 1
            if keys.get((I, J, tuple(sg), mono)) != sign:
                tree_ok = False
    print("%-46s %5d terms; d^2 = 0: %s (%d products); homogeneous (klrw grading): %s; dots %s; u %s; monotone %s; all %d tree terms present: %s" % (
        os.path.basename(path), len(data["terms"]), zero, nprod, "n/a (piece)" if hom is None else hom, dots, us, not nonmon, ntree, tree_ok), flush=True)
    return zero


if __name__ == "__main__":
    for p in sys.argv[1:]:
        verify(p)
