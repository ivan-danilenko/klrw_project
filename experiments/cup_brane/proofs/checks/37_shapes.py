"""
37 -- the shapes of the off-diagonal blocks seen through the local description (whole pairs): for every whole pair
recorded by 37_rule.py (37_data/rule_CASE.json.gz: middles U and coordinates X), the number b of delta=2 cosets, how
many of them have a same-colour inversion, whether a 2-path has an inversion move, the shape (Z, P, C, F by (k, b)),
the support pattern of X (rows sorted), the inversion pattern of the delta=2 cosets (which column is inversion-free),
and for (C) blocks: is the unique relation's coefficient vector the vector of +-1 read off X?

    sage -python 37_shapes.py CASE
"""
import os
import sys
import json
import gzip
import importlib
from collections import Counter
from fractions import Fraction

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
L = importlib.import_module("37_lib")


def main():
    case = sys.argv[1]
    C = L.Case(case, need_rel=False)
    d = json.load(gzip.open(os.path.join(HERE, "37_data", "rule_%s.json.gz" % case), "rt"))
    st = Counter()
    for key, r in d["rec"].items():
        T, V = map(int, key.split(","))
        Us = r["U"]
        k = len(Us)
        X = [[Fraction(x) for x in row] for row in r["X"]]
        b = len(X[0]) if X and X[0] else 0
        shp = "Z" if b == 0 else ("P" if b == 1 else ("F" if b == k else ("C" if b == k - 1 else "other")))
        if b == 0:
            st["%s k=%d" % (shp, k)] += 1
            continue
        D2 = L.Cosets(C.adj, C.st[T], C.st[V]).delta2()
        assert len(D2) == b
        inv = [L.make_move(C.R, C.st[T], C.st[V], c["d"]).ncc > 0 for c in D2]
        invp = any(C.move(T, U).ncc or C.move(U, V).ncc for U in Us)
        nfree = sum(1 for x in inv if not x)
        st["%s k=%d b=%d: %d inversion-free delta2 coset(s)%s" % (
            shp, k, b, nfree, "; some move with inversion" if invp else "")] += 1
        # support pattern of the inversion-free column(s)
        for j, x in enumerate(inv):
            if not x:
                nz = sum(1 for row in X if row[j])
                st["  %s: inversion-free coset hit by %d of %d 2-paths" % (shp, nz, k)] += 1
        nzrow = Counter(sum(1 for x in row if x) for row in X)
        st["  %s: #non-zero coordinates per 2-path %s" % (shp, dict(sorted(nzrow.items())))] += 1
    print(case)
    for kk, vv in sorted(st.items()):
        print("   %s: %d" % (kk, vv))


if __name__ == "__main__":
    main()
