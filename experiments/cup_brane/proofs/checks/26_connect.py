"""
26 (round 2) -- hypothesis (F4) of Theorem 26.12: the arrow quiver {(T, U): [q^1] C'_{TU} != 0} of the family of types
(whole states + complements, 26_data/terms_CASE.json) is connected; also re-checks (F1) in degrees <= 2 (C'_0 = I, symmetric,
non-negative) and [q^1] C' <= 1.  Pure python3 + numpy (basis theorem series of 26_terms.Pairing; no KLRW product).

    python3 26_connect.py CASE [CASE ...]
"""
import sys
import os
import importlib
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
K4 = importlib.import_module("26_koszul4")
W = importlib.import_module("26_whole")


def components(n, edges):
    uf = W.UF(n)
    for a, b in edges:
        uf.union(a, b)
    return len(set(uf.find(i) for i in range(n)))


for case in sys.argv[1:]:
    C, terms, types, nT, nW, cover, combos, sources, srcstate = K4.load(case)
    Cq, Hs, sidx = K4.combinatorics(case, C, types, nT, combos, srcstate)   # asserts C'_0 = I, symmetric, >= 0
    A = Cq[:, :, 1]
    ed = list(zip(*np.nonzero(A)))
    print("%s: %d types; C'_0 = I, symmetric, non-negative up to q^2: True; max [q^1]C' = %d; arrows %d; connected "
          "components of the arrow quiver: %d" % (case, nT, int(A.max()), len(ed), components(nT, ed)), flush=True)
