"""
22 -- Round 2: sizes of the local systems of a first-order lift WITHOUT solving them (enumeration only, no products).

    sage -python 22_sizes.py TYPE RANK NODE K M [--per-size N] [--bound B]

For N sampled sources U of every size of S_K (component S_K -> S_M, order 1) and all targets U2 of S_M with |U2| = |U|:
the number of unknowns of the complete ansatz (tier 2: all U2, complete parameter-1 degree pieces), of the bounded
ansatz on all U2 (exponents >= -B), and the number of (U2, braid) pairs with a non-empty piece (= klrw column products
the complete ansatz needs).  Compare with the unknowns of the systems actually solved (--vertex-log of 22_brane.py).
"""
import os
import sys
import json
import random
import importlib

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
BR = importlib.import_module("22_brane")
F = importlib.import_module("15_lib")


def main(argv):
    t, rank, node, k, m = argv[0], int(argv[1]), int(argv[2]), int(argv[3]), int(argv[4])
    per, bound = 5, 4
    a = argv[5:]
    i = 0
    while i < len(a):
        if a[i] == "--per-size":
            per = int(a[i + 1]); i += 2
        elif a[i] == "--bound":
            bound = int(a[i + 1]); i += 2
        else:
            raise SystemExit("unknown option " + a[i])
    B = BR.Brane(t, rank, node)
    B.only_edges = {(k, m)}
    B.max_order = 1
    B.module_maps()
    Sk, Sm = B.env[k], B.env[m]
    c = F.vsub(B.pot[k], B.pot[m])
    rng = random.Random(11)
    by = {}
    for U in Sk.vertices():
        by.setdefault(len(U), []).append(U)
    out = []
    for h in sorted(by):
        for U in (by[h] if len(by[h]) <= per else rng.sample(by[h], per)):
            sU = Sk.state(U)
            full = bnd = pairs = 0
            for U2 in B.verts_of_size(m, h):
                R = F.vadd(F.vsub(B.D(k, U), B.D(m, U2)), c)
                pc = B.sp.piece(sU, Sm.state(U2), R)
                full += len(pc)
                pairs += len(set(tuple(next(iter(x))[0].word()) for x in pc))
                bnd += len(B.bounded_piece(sU, Sm.state(U2), R, -bound))
            rec = dict(U=sorted(U), h=h, targets=len(B.verts_of_size(m, h)), complete_unknowns=full,
                       bounded_unknowns=bnd, column_products=pairs)
            out.append(rec)
            print(json.dumps(rec), flush=True)
            B._bound_caches()
            B.sp._piece.clear()
            B._bpiece.clear()
    print("SUMMARY by |U|: (max complete unknowns, max bounded unknowns, max column products)")
    for h in sorted(by):
        r = [x for x in out if x["h"] == h]
        print(h, max(x["complete_unknowns"] for x in r), max(x["bounded_unknowns"] for x in r),
              max(x["column_products"] for x in r))


if __name__ == "__main__":
    main(sys.argv[1:])
