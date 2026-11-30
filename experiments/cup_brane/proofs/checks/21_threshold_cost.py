"""
21, round 6, task (b): cost of the probe method on the truncated cube of the sl_8 omega_4 envelope (Lambda^4 C^8,
word 4321543265437654, red 4; the first minuscule cyclic stack with no failure of the recursion of 13, R13 section D).

    sage -python 21_threshold_cost.py [NVERT]

Measures (no probe is run): the setup of 13_lib.Rec (klrw algebra with 17 strands), the time of D(16, I) for NVERT
vertices of the truncated cube h = |I| <= 4 (random, plus the cyclic top {6, 12, 15, 16} and its subsets), whether
D(16, I) differs from the tree formula there, dim Vbar = prod n_c!, and the time of one minimal-braid-degree / one
basis enumeration between two states (all colour-preserving bijections are enumerated by 21_branes).
"""
import os
import sys
import time
import random
import itertools
import importlib
from math import factorial, comb
from collections import Counter

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)


def main():
    nv = int(sys.argv[1]) if len(sys.argv) > 1 else 20
    t0 = time.time()
    R13 = importlib.import_module("13_lib")
    BR = importlib.import_module("21_branes")
    TOP = importlib.import_module("21_top")
    from cupbrane import minuscule_word
    ct = ["A", 7]
    w = list(minuscule_word(ct, 4))
    print("word", "".join(map(str, w)), "slots", len(w), flush=True)
    R = R13.Rec(ct, 4, w)
    S = R.S
    print("setup %.0fs" % (time.time() - t0), flush=True)
    m = len(w)
    cnt = Counter(w)
    print("colour multiplicities %s; dim Vbar = prod n_c! = %d; N0 = %d; vertices with h <= 4: %d, h <= 5: %d" % (
        dict(cnt), eval("*".join(str(factorial(c)) for c in cnt.values())), sum(c * (c - 1) // 2 for c in cnt.values()),
        sum(comb(m, k) for k in range(5)), sum(comb(m, k) for k in range(6))), flush=True)
    top = frozenset({6, 12, 15, 16})
    rnd = random.Random(1)
    verts = [top] + [frozenset(x) for k in range(4) for x in itertools.combinations(sorted(top), k)]
    allv = [frozenset(x) for k in range(5) for x in itertools.combinations(range(1, m + 1), k)]
    verts += rnd.sample(allv, nv)
    tD = time.time()
    diff = 0
    for k, I in enumerate(verts):
        t1 = time.time()
        D = R.D(m, I)
        T = R.tree_D(m, I)
        same = set(D) == set(T) and all((D[K] - T[K]).is_zero() for K in D)
        if not same:
            diff += 1
        if k < 16 or not same:
            print("  D(16, %s): %d components, equal to the tree formula: %s  [%.1fs]" % (
                sorted(I), len(D), same, time.time() - t1), flush=True)
    print("%d vertices: %.1f s per vertex on average; %d differ from the tree formula" % (
        len(verts), (time.time() - tD) / len(verts), diff), flush=True)
    # enumeration cost between two states
    sts = [S.state(S.labels(I)) for I in verts[:6]]
    cs = [TOP.colstate(st) for st in sts]
    from degree_model import edges as dynkin_edges
    E = dynkin_edges(ct)
    t1 = time.time()
    nb = sum(1 for _ in BR.bijections(cs[0], cs[1]))
    mb = BR.min_braid_degree(E, cs[0], cs[1])
    print("one pair of states: %d colour-preserving bijections, minimal braid degree %d, %.2f s" % (
        nb, mb, time.time() - t1), flush=True)
    print("total %.0fs" % (time.time() - t0), flush=True)


if __name__ == "__main__":
    main()
