"""
42 -- self-test of the walker engine (42_lib) against front 39's full-orbit engine (39_lib, read-only import), same value
sets (same seed, same G ordering):
  (1) push-pulls Phi_D of random double cosets between random type states (all delta, with and without same-colour
      inversions): class coefficients on M_s at the base points (all Q value sets) equal;
  (2) 2-paths Z_TU Z_UV of random whole arrows (39's comp_base at the base point vs the walker through the product);
  (3) negative control: one walker coefficient changed -> mismatch detected.
For D6_w6 (runs <= 3 only for the comparison with 39) also the timing of both engines.

    python3 42_selftest.py CASE N [--seed S]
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
X = importlib.import_module("39_lib")
X.CASES["D6_w6"] = ("D", 6)
P = L.P


def same(cl, op39):
    """walker classes {rep: (Q,)} vs 39's base values {rep: (Q,)}"""
    k1 = set(k for k, v in cl.items() if v.any())
    k2 = set(k for k, v in op39.items() if v.any())
    if k1 != k2:
        return False
    return all((cl[k] == op39[k]).all() for k in k1)


def main():
    a = sys.argv[1:]
    case, n = a[0], int(a[1])
    seed = int(a[a.index("--seed") + 1]) if "--seed" in a else 4242
    rnd = random.Random(seed)
    Q = 4 if case == "D6_w6" else 8
    t0 = time.time()
    C = L.Case(case, Q=Q, seed=39)
    W = C.E
    L.log("%s: %d types (%d whole), %d arrows; walker engine |G| = %d, Q = %d, set-up %.1f s" % (
        case, C.n, C.nW, len(C.arrows), W.nG, Q, time.time() - t0))
    t0 = time.time()
    E = X.Eng(case, Counter(x for x in C.st[0] if x > 0), Q=Q, seed=39)
    L.log("39 engine set-up %.1f s; value sets identical: %s" % (time.time() - t0, E.V == W.V))
    st = Counter()
    tw, t39 = [], []
    maxrun = lambda s: max([ln for _, _, ln in L.runs(s)] + [1])
    whole = [T for T in range(C.n) if C.whole[T] and maxrun(C.st[T]) <= 3]
    # (1) push-pulls of random cosets
    for it in range(n):
        T, V = rnd.choice(whole), rnd.choice(whole)
        s, t = C.st[T], C.st[V]
        cos = L.cosets(W.adj, s, t)
        c = rnd.choice(cos[:20])
        inv = L.ncc_of(s, c["d"]) > 0
        t1 = time.time()
        S = W.pp(W.start(), s, t, c["d"])
        cl = W.classes(S, s)
        tw.append(time.time() - t1)
        t1 = time.time()
        op = E.base(E.pp(s, t, c["d"]))
        t39.append(time.time() - t1)
        ok = same(cl, op)
        st["(1) push-pull, %s inversion: walker = 39 engine: %s" % ("with" if inv else "without", ok)] += 1
        if it == 0 and cl:
            k0 = sorted(cl)[0]
            bad = dict(cl)
            bad[k0] = (bad[k0] + 1) % P
            st["(3) control (one coefficient + 1) detected: %s" % (not same(bad, op))] += 1
    # (2) 2-paths of whole arrows
    ww = [(x, y) for (x, y) in C.arrows if x in set(whole) and y in set(whole)]
    wset = set(whole)
    for it in range(n):
        T, U = rnd.choice(ww)
        Vs = [V for V in C.out[U] if V in wset]
        if not Vs:
            continue
        V = rnd.choice(Vs)
        s, u, v = C.st[T], C.st[U], C.st[V]
        c1 = [c for c in L.cosets(W.adj, s, u) if c["delta"] == 1]
        c2 = [c for c in L.cosets(W.adj, u, v) if c["delta"] == 1]
        if len(c1) != 1 or len(c2) != 1:
            st["(2) skipped (not exactly one delta = 1 coset)"] += 1
            continue
        t1 = time.time()
        S = W.pp(W.start(), u, v, c2[0]["d"])
        S = W.pp(S, s, u, c1[0]["d"])
        cl = W.classes(S, s)
        tw.append(time.time() - t1)
        t1 = time.time()
        A = E.pp(s, u, c1[0]["d"])
        Bb = E.base(E.pp(u, v, c2[0]["d"]))
        cb = E.comp_base(A, Bb, s, None)
        t39.append(time.time() - t1)
        ok = same(cl, cb)
        st["(2) 2-path at the base point: walker = 39 engine: %s" % ok] += 1
    L.log("RESULT %s selftest:" % case)
    for k, v in sorted(st.items()):
        L.log("   %6d  %s" % (v, k))
    for nm, ts in (("walker", tw), ("39 engine", t39)):
        ts = sorted(ts)
        L.log("   time %s: median %.4f s, mean %.4f s, max %.4f s over %d" % (
            nm, ts[len(ts) // 2], sum(ts) / len(ts), ts[-1], len(ts)))


if __name__ == "__main__":
    main()
