"""
R23f -- geometric description of the 117 types without a whole state (23 section 21), from the KLRW keys and the referee's
own matroid data (dictionary from weights; smoothness at p <=> deg_M(p) = dim K):  python3 R23f_nowhole.py
"""
import os
import json
from collections import Counter
HERE = os.path.dirname(os.path.abspath(__file__))
N = 9


def dictionary(d):
    col = dict((e, c) for e, c in d["elements"])
    out = {}
    for k, J in d["ideals"].items():
        w = [0, 1, 1, 1, 0, 0, 0]
        for e in J:
            c = col[e]
            w[c] -= 1
            w[c + 1] += 1
        out[int(k)] = "".join(str(i) for i in range(1, 7) if w[i] == 1)
    return out


def deg(p, F):
    P = set(int(x) for x in p)
    return sum(1 for i in P for j in range(1, 7) if j not in P and "".join(str(x) for x in sorted(P - {i} | {j})) in F)


def le(S, T):
    return all(a <= b for a, b in zip(sorted(S), sorted(T)))


D = json.load(open(os.path.join(HERE, "21_data", "r8_types_A5_w3.json")))
E = dictionary(D)
M = json.load(open(os.path.join(HERE, "23_data", "map26_A5_w3.json")))
nowhole = set(M["U_to_tid"][u] for u in M["U_to_tid"] if M["members"][int(u)] is None)
rows = {r["tid"]: r for r in D["rows"]}
sm = Counter()
ends = Counter()
curves = Counter()
for t in nowhole:
    r = rows[t]
    F = set(E[int(k)] for k in r["fixed_points"])
    d = N - r["ext"][0]
    smooth = [p for p in F if deg(p, F) == d]
    pmin = [p for p in F if all(le(p, q) for q in F)][0]
    pmax = [p for p in F if all(le(q, p) for q in F)][0]
    ends[(pmin in smooth, pmax in smooth)] += 1
    if len(smooth) == len(F):
        sm[(d, len(F))] += 1
    if d == 1:
        p, q = sorted(F)
        a = int((set(p) - set(q)).pop())
        b = int((set(q) - set(p)).pop())
        curves[abs(a - b)] += 1
allcurves = sum(1 for r in D["rows"] if N - r["ext"][0] == 1)
print("types without a whole state: %d" % len(nowhole))
print("smooth ones by (dim K, #fixed points): %s, total %d" % (sorted(sm.items()), sum(sm.values())))
print("T-curves among them: %d of %d, by root height: %s" % (sum(curves.values()), allcurves, sorted(curves.items())))
print("(smooth at p_min, smooth at p_max): %s" % dict(ends))
