"""
23, round 6 -- assemble the components of Lambda in T^*Gr(3,6) from the 20 cells (23_gr36cells.sh; the cell of 456 = the
whole chart of round 3, 23_data/gr36_all_456.json) and compute the global data of each component K:

  * the generic matroid M(K) = {S : p_S not identically 0 on K}  (= the fixed-point set K^T, 23 section 20.0),
    by reducing the 20 Pluecker minors of the chart matrix modulo a Groebner basis of the ideal of K in the chart;
  * check: the Bruhat-maximal element of M(K) is the point of the cell (every component is found in exactly one cell);
  * dim K, and at every fixed point p: deg_M(p) (number of basis exchanges) and whether K is smooth there (deg = dim).

    sage -python 23_gr36glue.py [K N] [--out 23_data/gr36_components.json]     (default 3 6; also validates on 2 4, 2 5)

Computation over GF(32003) like the cells.
"""
import sys
import os
import json
import itertools
from collections import Counter
from sage.all import GF, PolynomialRing, matrix

HERE = os.path.dirname(os.path.abspath(__file__))
P = 32003


def subsets(k, n):
    return [tuple(T) for T in itertools.combinations(range(n), k)]


def bruhat_le(S, T):
    return all(a <= b for a, b in zip(sorted(S), sorted(T)))


def name(S):
    return "".join(str(i + 1) for i in S)


def load_cell(k, n, S):
    tag = name(S)
    if (k, n) == (3, 6) and tag == "456":
        d = json.load(open(os.path.join(HERE, "23_data", "gr36_all_456.json")))
    else:
        d = json.load(open(os.path.join(HERE, "23_data", "cells", "A_%d_%d_%s.json" % (k, n, tag))))
    return d["anames"], d["comps"]


def chart_matrix(k, n, S, Ra):
    """U (n x k): U[S_a, a] = 1, U[j, a] = a{j}_{a} for j not in S (23_gt.chart convention: V = column span)"""
    U = matrix(Ra, n, k)
    for a_, i in enumerate(sorted(S)):
        U[i, a_] = 1
    for j in range(n):
        if j in S:
            continue
        for a_ in range(k):
            U[j, a_] = Ra("a%d_%d" % (j, a_))
    return U


def main():
    a = sys.argv[1:]
    k, n = (int(a[0]), int(a[1])) if len(a) >= 2 and a[0].isdigit() else (3, 6)
    N = k * (n - k)
    out = []
    bad = 0
    for S in subsets(k, n):
        anames, comps = load_cell(k, n, S)
        Ra = PolynomialRing(GF(P), anames, order="degrevlex")
        U = chart_matrix(k, n, S, Ra)
        minors = {T: U.matrix_from_rows(list(T)).det() for T in subsets(k, n)}
        for c in comps:
            I = Ra.ideal([Ra(f) for f in c["K"]])
            M = [T for T in subsets(k, n) if I.reduce(minors[T]) != 0]     # normal form modulo a Groebner basis of I
            mx = [T for T in M if all(bruhat_le(T2, T) for T2 in M)]
            ok = (mx == [tuple(S)])
            bad += (not ok)
            dimK = int(c["dimK"])
            deg = {}
            for T in M:
                d = 0
                for i in T:
                    for j in range(n):
                        if j in T:
                            continue
                        T2 = tuple(sorted(set(T) - {i} | {j}))
                        d += T2 in M
                deg[name(T)] = d
            out.append(dict(cell=name(S), dimK=dimK, fixed=[name(T) for T in M], deg=deg,
                            smooth_at=[name(T) for T in M if deg[name(T)] == dimK],
                            anames=anames, K=c["K"], smooth_at_cell_point=bool(c["smooth"]),
                            support=c.get("support"), pmax_ok=ok))
            assert all(deg[x] >= dimK for x in deg), "degree below dimension"
            assert c["smooth"] == (deg[name(S)] == dimK), "smoothness at the cell point disagrees"
    print("Gr(%d,%d): %d components from %d cells; p_max = cell point for %d (failures %d)" % (
        k, n, len(out), len(subsets(k, n)), len(out) - bad, bad))
    cd = Counter(o["dimK"] for o in out)
    print("by dim K: %s" % [cd.get(q, 0) for q in range(N + 1)])
    keys = Counter((tuple(o["fixed"]), o["dimK"]) for o in out)
    print("distinct keys (fixed-point set, dim K): %d; keys with 2+ components: %d" % (
        len(keys), sum(1 for v in keys.values() if v > 1)))
    npairs = sum(len(o["fixed"]) for o in out)
    nsm = sum(len(o["smooth_at"]) for o in out)
    print("(component, fixed point) pairs: %d; smooth: %d; singular: %d" % (npairs, nsm, npairs - nsm))
    if (k, n) == (2, 4) or (k, n) == (2, 5) or (k, n) == (2, 6):
        ref = json.load(open(os.path.join(HERE, "23_data", "gt_%d_%d.json" % (k, n))))
        rk = Counter((tuple(name(T) for T in sorted(tuple(x) for x in r["fixed"])), r["dimK"]) for r in ref)
        print("reference 23_gt (global charts, round 1): %d components; key multisets equal: %s" % (len(ref), rk == keys))
    if "--out" in a:
        json.dump(dict(k=k, n=n, prime=P, comps=out), open(a[a.index("--out") + 1], "w"), indent=0)


if __name__ == "__main__":
    main()
