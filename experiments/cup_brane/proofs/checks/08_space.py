"""
08 -- the space of all homogeneous elements in the component of a cyclic configuration, and where N_T sits in it
(proofs/08_cyclic_normal_form.md, §6.1).  Pure Python.

    python3 08_space.py 08_data/FILE.json [...]

For every inclusion-minimal cyclic configuration (j, F) of the word and its minimal vertex I0 = {j} u {b_p}
(if I0 is a vertex of the file): all homogeneous basis elements of e_{I0} A e_{J0} (homological degree -1,
dots allowed, every r-degree; 08_comb.candidates), grouped by bijection, with their number (= number of dot
monomials x unique parameter monomial), and the number of them carrying a non-zero coefficient in N_T.
"""
import os
import sys
import json
import itertools
import importlib
from collections import defaultdict, Counter

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
C8 = importlib.import_module("08_comb")


def n_dot_monomials(W, I, a):
    labs = [l for l in W.labels(I) if l != "W"]
    n = 1
    for c, k in a.items():
        nstr = sum(1 for l in labs if W.c(l) == c)
        from math import comb
        n *= comb(nstr + k - 1, k)
    return n


def main(path):
    data = json.load(open(path))
    W = C8.WordData(data["cartan_type"], data["red"], data["word"])
    verts = set(frozenset(v) for v in data["vertices"]) if "vertices" in data else None
    terms = defaultdict(list)
    for src, tgt, sg, mono, c in data["terms"]:
        terms[frozenset(src), frozenset(tgt), tuple(sg)].append((mono, c))
    for j, F in W.minimal_cyclic():
        I0 = frozenset({j} | {b for a, b in F})
        if verts is not None and I0 not in verts:
            continue
        J0 = frozenset((I0 - {j} - {b for a, b in F}) | {a for a, b in F})
        sig0 = list(W.slots)
        for a, b in F:
            sig0[a - 1], sig0[b - 1] = b, a
        sig0 = tuple(sig0)
        by = defaultdict(lambda: [0, Counter()])
        for (I, J, s, mono, a) in W.candidates(-1, sources=[I0], dots=True):
            if J != J0:
                continue
            by[s][0] += n_dot_monomials(W, I0, a)
            by[s][1][sum(a.values())] += 1
        print("%s red %d %s: config mover %d %s, component %s -> %s: %d bijections, %d homogeneous basis elements" % (
            W.ct, W.red, "".join(map(str, W.col)), j, F, sorted(I0), sorted(J0), len(by), sum(v[0] for v in by.values())))
        for s, (n, dc) in sorted(by.items(), key=lambda kv: (kv[0] != sig0, W.cycle_str(kv[0]))):
            used = terms.get((I0, J0, s), [])
            print("    %-30s %s elements %3d (by #dots %s); in N_T: %d" % (
                W.cycle_str(s), "[own bijection]" if s == sig0 else "               ", n, dict(dc), len(used)))


if __name__ == "__main__":
    for p in sys.argv[1:]:
        main(p)
