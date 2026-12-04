"""
39 -- exact klrw check (over Q, parameters set to 1 after the product) of the complement idempotents of a case: for a
random sample of complement types T, the element G_T = g_x - sum_W a_W b_W / lambda_W built in klrw from 35 Thm 35.2 with
the cosets and the (reconstructed) scalars recorded by 39_idem.py (39_klrw.K.G; recursion through complement summands):
  * G_T != 0 and G_T * G_T = G_T exactly;
  * g_x * G_T = G_T = G_T * g_x (G_T lies in g_x A g_x);
  * negative control: with one scalar lambda_W negated, G_T is no longer idempotent.

    sage -python 39_klrw_idem.py CASE NSAMPLE [--seed S] [--range LO:HI (all complements in the range; NSAMPLE ignored)]
"""
import os
import sys
import time
import random
import importlib
from fractions import Fraction
from collections import Counter

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
X = importlib.import_module("39_lib")
I = importlib.import_module("39_idem")
KL = importlib.import_module("39_klrw")
from sage.all import QQ  # noqa: E402


def same(L, a, b):
    d = L.lin((1, a), (-1, b))
    return not KL.K.at_one(d)


def main():
    a = sys.argv[1:]
    case, ns = a[0], int(a[1])
    seed = int(a[a.index("--seed") + 1]) if "--seed" in a else 39
    C = X.Case(case, Q=1)
    idem = {r["T"]: r for r in X.jload(os.path.join(X.DATA, "idem_%s.json.gz" % case))["rows"]}
    Kx = KL.K(C, idem)
    comps = sorted(idem)
    if "--range" in a:
        lo, hi = (int(v) for v in a[a.index("--range") + 1].split(":"))
        pick = [T for T in comps if lo <= T < hi]
        X.log("%s: all %d complement types in %d..%d" % (case, len(pick), lo, hi))
    else:
        pick = sorted(random.Random(seed).sample(comps, min(ns, len(comps))))
        X.log("%s: %d complement types sampled (seed %d): %s" % (case, len(pick), seed, pick))
    st = Counter()
    t0 = time.time()
    ctl_done = False
    for n, T in enumerate(pick):
        G = Kx.G(T)
        x = C.st[T]
        gx = Kx.gdiv_json(x)
        GG = Kx.L.mul(G, G)
        nz = bool(KL.K.at_one(G))
        idp = same(Kx.L, GG, G)
        lft = same(Kx.L, Kx.L.mul(gx, G), G)
        rgt = same(Kx.L, Kx.L.mul(G, gx), G)
        st["G_T != 0: %s" % nz] += 1
        st["G_T^2 = G_T exactly: %s" % idp] += 1
        st["g_x G_T = G_T = G_T g_x exactly: %s" % (lft and rgt)] += 1
        nsum = len(idem[T]["summands"])
        st["complements with a complement summand" if any(not C.whole[int(W)] for W in idem[T]["summands"])
           else "complements with whole summands only"] += 1
        if not ctl_done and all(C.whole[int(W)] for W in idem[T]["summands"]) and nsum >= 2:
            # control: negate lambda of the first summand
            info = idem[T]["info"]
            W0 = sorted(idem[T]["summands"], key=int)[0]
            old = info[W0]["lam"]
            info[W0]["lam"] = str(-Fraction(old))
            Kx.cache.pop(("G", T), None)
            Gc = Kx.G(T)
            st["control (one lambda negated): G no longer idempotent: %s" % (not same(Kx.L, Kx.L.mul(Gc, Gc), Gc))] += 1
            info[W0]["lam"] = old
            Kx.cache.pop(("G", T), None)
            ctl_done = True
        Kx.L.pc.clear()
        Kx.L.clear_klrw()
        if (n + 1) % 5 == 0 or n + 1 == len(pick):
            X.log("  %d / %d (%.0f s): %s" % (n + 1, len(pick), time.time() - t0, dict(st)))
    X.log("RESULT %s klrw idempotents:" % case)
    for k, v in sorted(st.items()):
        X.log("   %6d  %s" % (v, k))


if __name__ == "__main__":
    main()
