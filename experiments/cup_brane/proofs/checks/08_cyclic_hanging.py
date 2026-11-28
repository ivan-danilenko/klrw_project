"""
08 -- do the words contain H+ configurations whose hanging graph has a cycle?  (proofs/08_cyclic_normal_form.md, §8)

    sage -python 08_cyclic_hanging.py LISTFILE       (lines TYPE RANK RED WORD)

For the last slot m and every vertex I containing m, grows (as 06_lib.step_formula_row with SHARED) the forests
of H+ but accepting every connected unblocked hanging graph; counts those that are not trees (#links > #pairs).
"""
import sys, os, importlib, itertools
from collections import defaultdict
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
L = importlib.import_module("06_lib")
HP = importlib.import_module("08_hplus")

count = {"n": 0}
def counting(S, arcs, F):
    par = HP.hanging_parents_connected(S, arcs, F)
    if par is None:
        return None
    def inter(p, q):
        (a, b), (a2, b2) = sorted((p, q))
        return a < a2 < b < b2
    nl = sum(1 for p in F for arc in arcs if inter(p, arc) and L.adjacent(S, S.col(p[0]), S.col(arc[0])))
    nl += sum(1 for p, q in itertools.combinations(F, 2) if inter(p, q) and L.adjacent(S, S.col(p[0]), S.col(q[0])))
    if nl > len(F):
        count["n"] += 1
    return par

L._hanging_parents = counting
L.SHARED = True
for line in open(sys.argv[1]):
    t, r, red, w = line.split()
    S = L.Setup([t, int(r)], int(red), tuple(int(c) for c in w))
    count["n"] = 0
    for I in L.subsets(S.m):
        if S.m in I:
            L.step_formula_row(S, I, S.m)
    print(w, "cyclic hanging graphs:", count["n"], flush=True)
