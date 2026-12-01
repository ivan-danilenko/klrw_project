#!/usr/bin/env python3
"""
R29 Part 1(c): no two of the 32 948 classes are equal.  Fingerprint of a class b:  ([q^e] <b, m_t>)_{t in R, e <= EMAX}
for R = NR random states of the block (random black words, random red positions) plus NR random family states; equal
classes have equal fingerprints, so pairwise distinct fingerprints PROVE pairwise distinct classes.  The state series
G_{st} come from the project's C kernel (26_kern.Kernel.series, read-only; validated against R29_lib.Gram in
R29_kcheck.py); the class assembly (Laurent coefficients) is mine.
    python3 R29_distinct.py CASE FAMILY [NR] [EMAX]
"""
import sys, os, time, random, importlib, json
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import numpy as np
from R29_lib import Case, load_family
KM = importlib.import_module("26_kern"); W26 = importlib.import_module("26_whole")
T0 = time.time()
def log(*a):
    import resource
    print("[%7.1fs]" % (time.time() - T0), *a, "{%.2f GB}" % (resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**30), flush=True)
name, fampath = sys.argv[1], sys.argv[2]
NR = int(sys.argv[3]) if len(sys.argv) > 3 else 12
EMAX = int(sys.argv[4]) if len(sys.argv) > 4 else 8
case = Case(name); fam, kind = load_family(case, fampath)
states = sorted(set(s for b in fam for s in b))
rng = random.Random(2911)
blacks = [c for c, m in case.ncol.items() for _ in range(m)]
R = []
while len(R) < NR:
    w = blacks[:]; rng.shuffle(w)
    p = sorted(rng.sample(range(len(w) + 2), 2))
    s = []
    it = iter(w)
    for i in range(len(w) + 2):
        s.append(case.reds[0] if i == p[0] else case.reds[1] if i == p[1] else next(it))
    R.append(tuple(s))
R += rng.sample(states, NR)
Kmax = max(abs(k) for b in fam for r in b.values() for k in r)
EOFF = -40
K = KM.Kernel(W26.Case(name), threads=2)
allst = states + [r for r in R if r not in set(states)]
idx = {s: i for i, s in enumerate(allst)}
enc = K.encode(allst)
sidx = {s: i for i, s in enumerate(states)}
fp = np.zeros((len(fam), len(R), EMAX - EOFF + 1), dtype=np.int64)
for j, t in enumerate(R):
    I = np.arange(len(states)); J = np.full(len(states), idx[t])
    low, S = K.series(allst, enc, (I, J), EMAX + Kmax, eoff=EOFF)
    # class b = sum_s rho_s m_s:  [q^e]<b, m_t> = sum_s sum_k rho_{s,k} [q^{e-k}] G_{st}
    for T, b in enumerate(fam):
        acc = np.zeros(EMAX - EOFF + 1, dtype=np.int64)
        for s, rho in b.items():
            row = S[sidx[s]]
            for k, c in rho.items():
                # shift by k: acc[e] += c * row[e - k]
                # row has exponents EOFF .. EMAX + Kmax; acc[e] += c * row[e - k]
                if k >= 0:
                    acc[k:] += c * row[:EMAX - EOFF + 1 - k]
                else:
                    acc += c * row[-k:EMAX - EOFF + 1 - k]      # [fixed 10:05: the first version dropped the top |k| entries]
        fp[T, j] = acc
    log("reference state %d/%d done" % (j + 1, len(R)))
keys = {}
coll = []
for T in range(len(fam)):
    key = fp[T].tobytes()
    if key in keys:
        coll.append((keys[key], T))
    else:
        keys[key] = T
log("classes %d, distinct fingerprints %d, collisions %d %s" % (len(fam), len(keys), len(coll), coll[:10]))
neg = int((fp < 0).sum())
log("negative fingerprint coefficients (must be 0: <b, m_t> = dim_q Hom(P'_b, P'_t)): %d" % neg)
if neg:
    w = np.argwhere(fp < 0)[:10]
    log("   first negatives (class, ref, exponent):", [(int(a), int(b), int(c) + EOFF) for a, b, c in w])
