#!/usr/bin/env python3
"""
R29 Part 1(c): Gram pairings of a random sample of front 29's 160 new D6_w6 classes, by OWN brute force (R29_lib.Gram,
every bijection enumerated; no C kernel; classes read from 29_data/types_D6_w6.json.gz).
  S_new  = 30 random integral new classes (of 142) + 12 Laurent classes (the 10 with <= 106 states and the two largest
           shift-2 ones, 32933 and 32937),
  S_oth  = 40 random classes of index < 32788 (whole classes and 26's complements) + 17033 + 32805 (cover).
Computed: <x, y> for all unordered pairs in S_new and all pairs S_new x S_oth, from the LOWEST exponent (no truncation
below) up to q^2 (exact window).  Test: <x, x> in 1 + q N[[q]], <x, y> in q N[[q]] (x != y), on the computed window.
    python3 R29_gram_sample.py [SEED]
"""
import sys, os, time, random, json
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import numpy as np
from R29_lib import Case, Gram, load_family, lau_mul_series

T0 = time.time()
def log(*a):
    import resource
    print("[%7.1fs]" % (time.time() - T0), *a, "{%.2f GB}" % (resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**30), flush=True)

seed = int(sys.argv[1]) if len(sys.argv) > 1 else 2901
rng = random.Random(seed)
case = Case("D6_w6")
G = Gram(case, maxdeg=6)
fam, kind = load_family(case, os.path.join(HERE, "29_data/types_D6_w6.json.gz"))
integ = rng.sample(range(32788, 32930), 30)
laur = [i for i in range(32930, 32948) if len(fam[i]) <= 106] + [32933, 32937]
S_new = sorted(integ + laur)
S_oth = sorted(rng.sample(range(0, 32788), 40)) + [17033, 32805]
S_oth = sorted(set(S_oth) - set(S_new))
log("S_new", len(S_new), S_new); log("S_oth", len(S_oth), S_oth)

cache = {}
def gser(s, t):
    key = (s, t) if s <= t else (t, s)
    r = cache.get(key)
    if r is None:
        r = np.array(G.series(*key), dtype=np.int64)
        cache[key] = r
    return r

def pair(x, y):
    Kx = max(abs(k) for r in fam[x].values() for k in r)
    Ky = max(abs(k) for r in fam[y].values() for k in r)
    tot = np.zeros(G.maxdeg - G.OFF + 1, dtype=np.int64)
    for s, rs in fam[x].items():
        acc = np.zeros_like(tot)
        for t, rt in fam[y].items():
            acc += lau_mul_series(rt, gser(s, t), G.OFF, G.maxdeg)
        tot += lau_mul_series(rs, acc, G.OFF, G.maxdeg)
    return tot, G.maxdeg - Kx - Ky

res = []
fails = 0
jobs = [(a, b) for i, a in enumerate(S_new) for b in S_new[i:]] + [(a, b) for a in S_new for b in S_oth]
jobs.sort(key=lambda ab: len(fam[ab[0]]) * len(fam[ab[1]]))
for k, (a, b) in enumerate(jobs):
    ser, hi = pair(a, b)
    nz = [e for e in range(G.OFF, hi + 1) if ser[e - G.OFF]]
    low = nz[0] if nz else None
    coeffs = {e: int(ser[e - G.OFF]) for e in range(G.OFF, hi + 1) if ser[e - G.OFF]}
    if a == b:
        ok = (low == 0 and coeffs[0] == 1 and all(c > 0 for c in coeffs.values()))
    else:
        ok = (low is None or low >= 1) and all(c > 0 for c in coeffs.values())
    if not ok:
        fails += 1
        log("FAIL", a, b, kind[a], kind[b], coeffs)
    res.append({"a": a, "b": b, "window_hi": hi, "coeffs": coeffs, "ok": ok})
    if k % 200 == 0 or len(fam[a]) * len(fam[b]) > 20000:
        log("%d/%d  <%d,%d> (%s,%s; %d x %d states) window <= q^%d: %s  %s  [cache %d]" % (
            k, len(jobs), a, b, kind[a], kind[b], len(fam[a]), len(fam[b]), hi, coeffs, "ok" if ok else "FAIL", len(cache)))
        if len(cache) > 1500000: cache.clear()
log("DONE: %d class pairs (%d diagonal), failures %d" % (len(jobs), sum(1 for a, b in jobs if a == b), fails))
os.makedirs(os.path.join(HERE, "R29_data"), exist_ok=True)
json.dump({"S_new": S_new, "S_oth": S_oth, "results": res}, open(os.path.join(HERE, "R29_data/gram_sample_D6_w6.json"), "w"))
