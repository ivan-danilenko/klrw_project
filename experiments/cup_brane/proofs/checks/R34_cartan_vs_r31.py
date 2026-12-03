#!/usr/bin/env python3
"""
R34 (referee of 34) -- compare 34's products-free C' mod q^4 (34_data/cartan_CASE.json.gz) with the product-based data of
R31 (R31_data/rel_CASE.json.gz: arrows, 2-path middles, relation spaces; R31_data/dimA3_CASE.json.gz: dim A_3 per pair):
  * arrows {[q^1] = 1} = R31's arrow list;
  * [q^2]C'_TV = #2-paths - dim R(T,V) at every pair joined by 2-paths (T = V included), and [q^2] = 0 elsewhere
    (i.e. B_2 is spanned by the 2-paths, at the level of dimensions);
  * [q^3]C'_TW = R31's dim A_3(T,W) at every pair joined by 3-paths, and [q^3] = 0 at every pair NOT joined by 3-paths
    (34's existence check only looks at pairs joined by 3-paths).
Pure data comparison; no import of 34_*.

    python3 R34_cartan_vs_r31.py CASE
"""
import os
import sys
import json
import gzip
from collections import defaultdict
from fractions import Fraction

HERE = os.path.dirname(os.path.abspath(__file__))


def jl(p):
    return json.load(gzip.open(p, "rt"))


def rank(rows):
    piv = {}
    for v in rows:
        r = {k: c for k, c in v.items() if c}
        while r:
            p = min(r)
            if p in piv:
                f = r[p]
                for k, c in piv[p].items():
                    r[k] = r.get(k, 0) - f * c
                r = {k: c for k, c in r.items() if c}
            else:
                piv[p] = {k: c / r[p] for k, c in r.items()}
                break
    return len(piv)


def main():
    case = sys.argv[1]
    a = jl(os.path.join(HERE, "34_data", "cartan_%s.json.gz" % case))
    r = jl(os.path.join(HERE, "R31_data", "rel_%s.json.gz" % case))
    dA3 = jl(os.path.join(HERE, "R31_data", "dimA3_%s.json.gz" % case))
    n = a["ntypes"]
    arr = sorted(tuple(x) for x in a["arrows"])
    arr31 = sorted(tuple(x) for x in r["arrows"])
    print("%s: %d types; arrows 34 %d, R31 %d, equal %s" % (case, n, len(arr), len(arr31), arr == arr31))
    out = defaultdict(list)
    for (x, y) in arr:
        out[x].append(y)
    c2 = a["c2"]
    c3 = a["c3"]
    # 2-path middles from the arrows
    mids = defaultdict(set)
    for T in range(n):
        for U in out[T]:
            for V in out[U]:
                mids[(T, V)].add(U)
    bad2 = 0
    for (T, V), Us in mids.items():
        rel = r["rel"].get("%d,%d" % (T, V), [])
        dimR = rank([{int(U): Fraction(c) for U, c in row} for row in rel])
        b = len(Us) - dimR
        if c2.get("%d,%d" % (T, V), 0) != b:
            bad2 += 1
    extra2 = sum(1 for k in c2 if tuple(int(x) for x in k.split(",")) not in mids)
    print("  [q^2] vs #2-paths - dim R: mismatches %d of %d pairs joined by 2-paths; [q^2] != 0 at pairs without 2-paths: %d"
          % (bad2, len(mids), extra2))
    # 3-paths
    reach3 = set()
    for T in range(n):
        for (T2, V), Us in [((T, V), mids[(T, V)]) for V in range(n) if (T, V) in mids]:
            for W in out[V]:
                reach3.add((T, W))
    bad3 = 0
    for k, v in dA3.items():
        if c3.get(k, 0) != v:
            bad3 += 1
    keys3 = set(tuple(int(x) for x in k.split(",")) for k in dA3)
    extra3 = [k for k in c3 if tuple(int(x) for x in k.split(",")) not in reach3]
    print("  pairs joined by 3-paths %d; R31 dimA3 entries %d (same set: %s); [q^3] vs R31 dim A_3: mismatches %d; "
          "[q^3] != 0 at pairs NOT joined by 3-paths: %d %s" % (len(reach3), len(dA3), keys3 == reach3, bad3,
                                                               len(extra3), extra3[:5]))


if __name__ == "__main__":
    main()
