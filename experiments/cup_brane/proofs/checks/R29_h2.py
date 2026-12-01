#!/usr/bin/env python3
"""
R29 Part 3(c): the h = 2 total of the D6_w6 terms from the Gram data, independently of 29_thresh.py:
   E(2) total = sum_U (C_1^2)_{Uc} - sum_U [q^2]C'_{Uc} = sum_{V ~ c} deg(V) * C_1[V,c] - sum_U [q^2] C'_{Uc},
deg(V) = sum_U [q^1] C'_{UV} (row sums of the arrow matrix).  The cover row (arrows of c and [q^2]) is read from
R29_data/coverrow_D6_w6.json (own brute force, R29_coverrow.py); the rows of the neighbours V use the C kernel's state
series (validated in R29_kcheck.py) with my own class assembly, exact to q^1.
    python3 R29_h2.py
"""
import sys, os, time, importlib, json
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import numpy as np
from R29_lib import Case, load_family
KM = importlib.import_module("26_kern"); W26 = importlib.import_module("26_whole")
T0 = time.time()
def log(*a):
    import resource
    print("[%7.1fs]" % (time.time() - T0), *a, "{%.2f GB}" % (resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**30), flush=True)
case = Case("D6_w6"); fam, kind = load_family(case, os.path.join(HERE, "29_data/types_D6_w6.json.gz"))
cr = json.load(open(os.path.join(HERE, "R29_data/coverrow_D6_w6.json")))["32805"]
arrows = {int(k): v for k, v in cr["arrows"].items()}
q2 = {int(k): v for k, v in cr["q2"].items()}
log("cover 32805: arrows %d (sum %d), sum_U [q^2]C'_Uc = %d" % (len(arrows), sum(arrows.values()), sum(q2.values())))
states = sorted(set(s for b in fam for s in b)); sidx = {s: i for i, s in enumerate(states)}
K = KM.Kernel(W26.Case("D6_w6"), threads=2)
enc = K.encode(states)
LO, HI = -40, 3          # window of the state-level column (exact: the kernel counts from LO, asserted below)
W = HI - LO + 1
deg = {}
for n_, V in enumerate(sorted(arrows)):
    bV = fam[V]
    KV = max(abs(k) for r in bV.values() for k in r)
    colV = np.zeros((len(states), W), dtype=np.int64)       # [q^e] <m_t, b_V>, e = LO..HI
    for s, rho in bV.items():
        I = np.arange(len(states)); J = np.full(len(states), sidx[s])
        low, S = K.series(states, enc, (I, J), HI + KV, eoff=LO - KV)
        assert low.min() >= LO - KV + 2, "kernel window too high"
        for k, c in rho.items():
            colV += c * S[:, KV - k: KV - k + W]               # [q^e](q^k G) = G[e - k]
    tot = 0; bad = 0
    for U, bU in enumerate(fam):
        acc = {0: 0, 1: 0}
        neg = 0
        for t, rho in bU.items():
            for k, c in rho.items():
                for e in (-2, -1, 0, 1):
                    if e in acc or True:
                        val = c * int(colV[sidx[t], e - k - LO])
                        if e < 0:
                            neg += val
                        else:
                            acc[e] += val
        if acc[0] != (1 if U == V else 0) or acc[1] < 0:
            bad += 1
        tot += acc[1]
    deg[V] = tot
    log("neighbour %d/%d: class %d (%s, %d states): deg %d, row violations %d" % (n_ + 1, len(arrows), V, kind[V], len(bV), tot, bad))
S1 = sum(deg[V] * arrows[V] for V in arrows)
log("sum_{V~c} deg(V) C_1[V,c] = %d;  sum_U [q^2]C'_Uc = %d;  h=2 total E(2) = %d" % (S1, sum(q2.values()), S1 - sum(q2.values())))
json.dump({"deg": {str(k): v for k, v in deg.items()}, "E2": S1 - sum(q2.values())}, open(os.path.join(HERE, "R29_data/h2_D6_w6.json"), "w"))
