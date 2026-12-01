#!/usr/bin/env python3
"""
R29: cross-check of the own brute-force Gram series (R29_lib.Gram) against the project's C kernel (26_kern.Kernel.series,
used read-only), on random pairs of states taken from 29's D6_w6 type list (and random permutations of them), all
exponents from the lowest up to 4.    python3 R29_kcheck.py [NPAIRS]
"""
import sys, os, time, random, importlib
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import numpy as np
from R29_lib import Case, Gram, load_family
KM = importlib.import_module("26_kern"); W26 = importlib.import_module("26_whole")
T0 = time.time()
def log(*a): print("[%6.1fs]" % (time.time() - T0), *a, flush=True)
npairs = int(sys.argv[1]) if len(sys.argv) > 1 else 300
case = Case("D6_w6"); G = Gram(case, maxdeg=4)
fam, kind = load_family(case, os.path.join(HERE, "29_data/types_D6_w6.json.gz"))
states = sorted(set(s for b in fam for s in b))
rng = random.Random(29)
# also random shuffles of black letters between/around the reds
extra = []
for _ in range(200):
    s = list(rng.choice(states)); rng.shuffle(s); extra.append(tuple(s))
pool = states + extra
pairs = [(rng.choice(pool), rng.choice(pool)) for _ in range(npairs)]
c26 = W26.Case("D6_w6"); K = KM.Kernel(c26, threads=2)
allst = sorted(set(x for p in pairs for x in p)); idx = {s: i for i, s in enumerate(allst)}
enc = K.encode(allst)
I = np.array([idx[a] for a, b in pairs]); J = np.array([idx[b] for a, b in pairs])
low, S = K.series(allst, enc, (I, J), 4, eoff=-40)
bad = 0; lows = []
t1 = time.time()
for k, (a, b) in enumerate(pairs):
    mine = G.series(a, b)
    m = [int(mine[e - G.OFF]) for e in range(-40, 5)]
    kk = [int(x) for x in S[k][:45]]
    lows.append(next((e for e in range(G.OFF, 5) if mine[e - G.OFF]), None))
    if m != kk:
        bad += 1
        if bad <= 5: log("MISMATCH", case.fmt(a), "|", case.fmt(b), m[:12], kk[:12])
log("pairs %d  mismatches %d  (own brute force %.1f ms/pair; lowest exponents min %s max %s)" % (
    len(pairs), bad, 1000 * (time.time() - t1) / len(pairs), min(x for x in lows if x is not None), max(x for x in lows if x is not None)))
