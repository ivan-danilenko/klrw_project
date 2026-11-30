#!/usr/bin/env python3
"""
26 round 3 -- comparison of front 26's Ext polynomials (26_data/terms_CASE.json: KLRW combinatorics + Theorem 26.12, no
brane) with front 23's geometric result (23_data/thr_CASE.json: components K of the zero fibre, Ext = t^codim IP(K)(t^2)),
computed blind of each other.  Read-only on front 23's file.  No common labelling of types and components exists (23's
components carry no KLRW state), so the comparison is by multisets of Ext polynomials, split by dim K = deg P.

    python3 26_cmp23.py CASE
"""
import os
import sys
import json
from collections import Counter

HERE = os.path.dirname(os.path.abspath(__file__))


def main():
    name = sys.argv[1]
    g = json.load(open(os.path.join(HERE, "23_data", "thr_%s.json" % name)))
    m = json.load(open(os.path.join(HERE, "26_data", "terms_%s.json" % name)))
    N = g["N"]
    mine = Counter()
    for t in m["types"]:
        e = t["ext"][:2 * N + 1]
        z = min(h for h, x in enumerate(e) if x)
        assert all(e[h] == 0 for h in range(z + 1, 2 * N + 1, 2)), "parity"
        mine[(z, tuple(e[h] for h in range(z, 2 * N - z + 1, 2)))] += 1
    geo = Counter()
    for z, P, c in g["ext_classes"]:
        geo[(z, tuple(P))] += c
    print("%s: front 23 file recorded %s; components found %s of %s, with IP %d (%d distinct Ext); front 26: %d types "
          "(%d distinct Ext)" % (name, g.get("recorded"), g.get("components_found"), g.get("expected_total"),
                                 sum(geo.values()), len(geo), sum(mine.values()), len(mine)))
    print("23 shape t^z P(t^2), z + deg P = N, P palindromic: %s" % all(z + len(P) - 1 == N and P == P[::-1] for (z, P) in geo))
    dk = lambda k: len(k[1]) - 1
    found = g.get("by_dimK")
    for d in range(N + 1):
        a = {k: c for k, c in geo.items() if dk(k) == d}
        b = {k: c for k, c in mine.items() if dk(k) == d}
        sub = all(b.get(k, 0) >= c for k, c in a.items())
        print("  dim K = %2d: 26 types %4d (%d Ext classes, %5d summands) | 23 found %s, with IP %4d (%d classes, %5d summands) "
              "| %s" % (d, sum(b.values()), len(b), sum(c * sum(k[1]) for k, c in b.items()),
                        found[d] if found else "?", sum(a.values()), len(a), sum(c * sum(k[1]) for k, c in a.items()),
                        "EQUAL multisets" if a == b else ("23 is a sub-multiset of 26" if sub else "CONTRADICTION")))
    extra = {k: c for k, c in geo.items() if c > mine.get(k, 0)}
    print("RESULT: Ext classes of 23 exceeding 26's multiplicity: %d; 23's partial multiset is %s 26's" % (
        len(extra), "contained in" if not extra else "NOT contained in"))


if __name__ == "__main__":
    main()
