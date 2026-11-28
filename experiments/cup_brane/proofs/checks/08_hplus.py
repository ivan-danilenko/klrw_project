"""
08 -- the homotopy H++ : H+ of 06 Def. 8.1 without the tree condition on the hanging graph
(proofs/08_cyclic_normal_form.md, §8).

    sage -python 08_hplus.py TYPE RANK RED WORD [--residual-only] [--auto]     (as 08_hsolve.py, with h = H++)

H++ (conjectural): chains a_1 < ... < a_s < m of the colour of m outside I, and every set F of exchange
pairs (H+ candidates: b < m, a not in I, b in I, plus pairs starting at a chain slot a_i, i >= 2) such that
no pair of F is blocked (against an arc or another pair of F) and the hanging graph (root = the chain arcs)
is CONNECTED -- cycles allowed.  Coefficient as in Conjecture H: eps * (-r_c)^s * prod_{a in Same - chain}
(x_a - x_m) * prod_{p in F} r_p t_{c(p), c(x_p)} eps_p, where the parent/connector x_p of every pair is the
one of the breadth-first spanning tree of the hanging graph (root first, pairs in sorted order); for a
tree this is 06_lib.step_formula_row exactly.
"""
import os
import sys
import itertools
import importlib
from collections import defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
L = importlib.import_module("06_lib")
H = importlib.import_module("08_hsolve")


def hanging_parents_connected(S, arcs, F):
    def inter(p, q):
        (a, b), (a2, b2) = sorted((p, q))
        return a < a2 < b < b2
    links = defaultdict(list)
    for p in F:
        for arc in arcs:
            if inter(p, arc):
                if S.col(p[0]) == S.col(arc[0]):
                    return None
                if L.adjacent(S, S.col(p[0]), S.col(arc[0])):
                    conn = arc[0] if p[0] < arc[0] else arc[1]
                    links["root"].append((p, conn))
    for p, q in itertools.combinations(F, 2):
        if inter(p, q):
            if S.col(p[0]) == S.col(q[0]):
                return None
            if L.adjacent(S, S.col(p[0]), S.col(q[0])):
                lo, hi = sorted((p, q))
                links[lo].append((hi, lo[1]))
                links[hi].append((lo, hi[0]))
    par, queue, seen = {}, ["root"], {"root"}
    while queue:
        x = queue.pop(0)
        for child, conn in sorted(links.get(x, []), key=lambda z: (z[0], z[1])):
            if child in seen:
                continue
            seen.add(child)
            par[child] = conn
            queue.append(child)
    return par if len(seen) == len(F) + 1 else None


def install():
    L._hanging_parents = hanging_parents_connected
    L.SHARED = True


if __name__ == "__main__":
    install()
    H.main()
