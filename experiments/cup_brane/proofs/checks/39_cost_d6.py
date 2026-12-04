"""
39 -- cost model: time front 39's engine on a sample of D_6 omega_6 (half-spin, 17 strands, |G| = 3456) whole arrows and
whole 2-paths (states with runs <= 3 only: the run-4 idempotent is not implemented), and on the same number of sl_7 omega_3
arrows, single process.  Nothing of D_6 omega_6 is computed beyond these timings.
Data (read-only): 29_data/types_D6_w6.json.gz (whole states), 29_data/arrows_D6_w6.json.gz (type order assumed
"whole, new, new_laurent", as in 34 §5 / 37 §7, confirmed by R37).

    sage -python 39_cost_d6.py NARROWS [--Q 8]
"""
import os
import sys
import time
import random
import importlib
from collections import Counter, defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
X = importlib.import_module("39_lib")
X.CASES["D6_w6"] = ("D", 6)


def main():
    na = int(sys.argv[1])
    Q = int(sys.argv[sys.argv.index("--Q") + 1]) if "--Q" in sys.argv else 8
    rnd = random.Random(39)
    ty = X.jload(os.path.join(HERE, "29_data", "types_D6_w6.json.gz"))
    whole = [X.parse_state(s) for s in ty["whole"]]
    ar = X.jload(os.path.join(HERE, "29_data", "arrows_D6_w6.json.gz"))
    arrows = [tuple(a[:2]) for a in (ar["arrows"] if isinstance(ar, dict) else ar)]     # entries (T, U, [q^1]C')
    nW = len(whole)
    ww = [(a, b) for a, b in arrows if a < nW and b < nW and max(ln for _, _, ln in X.runs(whole[a])) <= 3 and
          max(ln for _, _, ln in X.runs(whole[b])) <= 3]
    X.log("D6_w6: %d whole types, %d arrows, %d whole-whole arrows with runs <= 3" % (nW, len(arrows), len(ww)))
    t0 = time.time()
    E = X.Eng("D6_w6", Counter(a for a in whole[0] if a > 0), Q=Q)
    X.log("engine: |G| = %d, Q = %d, setup %.0f s" % (E.nG, Q, time.time() - t0))
    out = defaultdict(list)
    for (a, b) in ar_sample(ww, na, rnd):
        cs = [c for c in X.cosets(E.adj, whole[a], whole[b]) if c["delta"] == 1]
        if len(cs) != 1:
            continue
        t1 = time.time()
        Z = E.pp(whole[a], whole[b], cs[0]["d"])
        dt = time.time() - t1
        out["arrow"].append((dt, len(Z), X.ncc_of(whole[a], cs[0]["d"])))
    for kind, v in out.items():
        ts = sorted(x[0] for x in v)
        X.log("%s: %d timed, median %.3f s, mean %.3f s, max %.3f s; keys median %d max %d; with inversions %d" % (
            kind, len(v), ts[len(ts) // 2], sum(ts) / len(ts), ts[-1], sorted(x[1] for x in v)[len(v) // 2],
            max(x[1] for x in v), sum(1 for x in v if x[2])))
    # 2-paths through the timed arrows: compose at the base point
    outs = defaultdict(list)
    for a, b in ww:
        outs[a].append(b)
    times = []
    for (a, b) in ar_sample(ww, max(5, na // 4), rnd):
        for c in outs.get(b, [])[:3]:
            cs1 = [x for x in X.cosets(E.adj, whole[a], whole[b]) if x["delta"] == 1]
            cs2 = [x for x in X.cosets(E.adj, whole[b], whole[c]) if x["delta"] == 1]
            if len(cs1) != 1 or len(cs2) != 1:
                continue
            A = E.pp(whole[a], whole[b], cs1[0]["d"])
            B = E.base(E.pp(whole[b], whole[c], cs2[0]["d"]))
            t1 = time.time()
            E.comp_base(A, B, whole[a], None)
            times.append(time.time() - t1)
    if times:
        times.sort()
        X.log("2-path at the base point (all classes): %d timed, median %.4f s, max %.4f s" % (
            len(times), times[len(times) // 2], times[-1]))
    # W blocks: the push-pulls Psi_D of the delta = 2 cosets of random whole pairs joined by 2-paths (the N matrix)
    pairs = set()
    for (a, b) in ar_sample(ww, 200, rnd):
        for c in outs.get(b, []):
            if c != a:
                pairs.add((a, c))
    pairs = rnd.sample(sorted(pairs), min(30, len(pairs)))
    tp, nb, ninv = [], [], 0
    for (a, c) in pairs:
        t1 = time.time()
        D2 = [x for x in X.cosets(E.adj, whole[a], whole[c]) if x["delta"] == 2]
        for x in D2:
            E.pp(whole[a], whole[c], x["d"])
            ninv += int(X.ncc_of(whole[a], x["d"]) > 0)
        tp.append(time.time() - t1)
        nb.append(len(D2))
    if tp:
        tp.sort()
        X.log("W blocks: %d whole pairs, b = |Delta_2| mean %.2f max %d (%d cosets with an inversion); cosets + push-pulls "
              "per pair: median %.3f s, mean %.3f s, max %.3f s" % (len(tp), sum(nb) / len(nb), max(nb), ninv,
                                                                   tp[len(tp) // 2], sum(tp) / len(tp), tp[-1]))
    X.log("RESULT cost sample D6_w6 done [%.0f s]" % (time.time() - t0))


def ar_sample(lst, n, rnd):
    return rnd.sample(lst, min(n, len(lst)))


if __name__ == "__main__":
    main()
