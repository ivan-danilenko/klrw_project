"""
42 -- timings of the walker engine (42_lib) at D_6 omega_6 (or another case): random whole arrows (the delta = 1 push-pull
at the base point, classes on M_s) and random whole 2-paths T -> U -> V (product of the two push-pulls at the base
point); also the coset enumeration.  Distributions (median, mean, p90, p99, max) and the walker state sizes.

    python3 42_time.py CASE N [--seed S] [--Q Q]
"""
import os
import sys
import time
import random
import importlib
from collections import Counter

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
L = importlib.import_module("42_lib")


def dist(ts):
    ts = sorted(ts)
    n = len(ts)
    if not n:
        return "none"
    return "median %.4f, mean %.4f, p90 %.4f, p99 %.4f, max %.4f s (n = %d)" % (
        ts[n // 2], sum(ts) / n, ts[min(n - 1, int(0.9 * n))], ts[min(n - 1, int(0.99 * n))], ts[-1], n)


def main():
    a = sys.argv[1:]
    case, n = a[0], int(a[1])
    seed = int(a[a.index("--seed") + 1]) if "--seed" in a else 4243
    Q = int(a[a.index("--Q") + 1]) if "--Q" in a else 4
    rnd = random.Random(seed)
    t0 = time.time()
    C = L.Case(case, Q=Q, seed=39)
    E = C.E
    L.log("%s: %d types (%d whole), %d arrows, |G| = %d, Q = %d, set-up %.1f s" % (
        case, C.n, C.nW, len(C.arrows), E.nG, Q, time.time() - t0))
    wh = set(T for T in range(C.n) if C.whole[T])
    ww = [(x, y) for (x, y) in C.arrows if x in wh and y in wh]
    tc, ta, tp, hs, ncos = [], [], [], [], []
    st = Counter()
    for it in range(n):
        T, U = rnd.choice(ww)
        s, u = C.st[T], C.st[U]
        t1 = time.time()
        cos = L.cosets(E.adj, s, u)
        tc.append(time.time() - t1)
        ncos.append(len(cos))
        c1 = [c for c in cos if c["delta"] == 1]
        st["arrow: %d delta = 1 cosets, min delta %d" % (len(c1), cos[0]["delta"])] += 1
        t1 = time.time()
        S = E.pp(E.start(), s, u, c1[0]["d"])
        cl = E.classes(S, s)
        ta.append(time.time() - t1)
        hs.append(len(S[0]))
        Vs = [V for V in C.out[U] if V in wh]
        V = rnd.choice(Vs)
        v = C.st[V]
        c2 = [c for c in L.cosets(E.adj, u, v) if c["delta"] == 1]
        t1 = time.time()
        S = E.pp(E.start(), u, v, c2[0]["d"])
        S = E.pp(S, s, u, c1[0]["d"])
        cl = E.classes(S, s)
        tp.append(time.time() - t1)
        hs.append(len(S[0]))
        if (it + 1) % 50 == 0:
            L.log("  %d / %d: arrow %s | 2-path %s" % (it + 1, n, dist(ta), dist(tp)))
    L.log("RESULT %s walker timings (Q = %d):" % (case, Q))
    L.log("   coset enumeration s -> u: %s; cosets per pair: median %d, max %d" % (
        dist(tc), sorted(ncos)[len(ncos) // 2], max(ncos)))
    L.log("   whole arrow (delta = 1 push-pull, classes): %s" % dist(ta))
    L.log("   whole 2-path (two push-pulls, classes): %s" % dist(tp))
    L.log("   walker state size (points): median %d, max %d" % (sorted(hs)[len(hs) // 2], max(hs)))
    for k, v in sorted(st.items()):
        L.log("   %6d  %s" % (v, k))


if __name__ == "__main__":
    main()
