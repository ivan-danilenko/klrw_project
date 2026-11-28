"""
08 -- variant H+' of H+ (proofs/08_cyclic_normal_form.md, §8): a hanging pair that starts at a chain slot
(the 'shared' pairs of 06 Def. 8.1) is never blocked by, nor linked to, a chain arc; everything else as in
06_lib (tree condition kept).  Test: sage -python 08_hplus2.py TYPE RANK RED WORD --residual-only
"""
import os, sys, itertools, importlib
from collections import defaultdict
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
L = importlib.import_module("06_lib")
H = importlib.import_module("08_hsolve")


def hanging_parents_shared(S, arcs, F):
    ends = {x for arc in arcs for x in arc}
    def inter(p, q):
        (a, b), (a2, b2) = sorted((p, q))
        return a < a2 < b < b2
    links = defaultdict(list)
    n_links = 0
    for p in F:
        if p[0] in ends:
            continue
        for arc in arcs:
            if inter(p, arc):
                if S.col(p[0]) == S.col(arc[0]):
                    return None
                if L.adjacent(S, S.col(p[0]), S.col(arc[0])):
                    conn = arc[0] if p[0] < arc[0] else arc[1]
                    links["root"].append((p, conn))
                    n_links += 1
    for p, q in itertools.combinations(F, 2):
        if inter(p, q):
            if S.col(p[0]) == S.col(q[0]):
                return None
            if L.adjacent(S, S.col(p[0]), S.col(q[0])):
                lo, hi = sorted((p, q))
                links[lo].append((hi, lo[1]))
                links[hi].append((lo, hi[0]))
                n_links += 1
    if n_links != len(F):
        return None
    par, stack, seen = {}, ["root"], {"root"}
    while stack:
        x = stack.pop()
        for child, conn in links.get(x, []):
            if child in seen:
                continue
            seen.add(child); par[child] = conn; stack.append(child)
    return par if len(seen) == len(F) + 1 else None


if __name__ == "__main__":
    L._hanging_parents = hanging_parents_shared
    H.main()
