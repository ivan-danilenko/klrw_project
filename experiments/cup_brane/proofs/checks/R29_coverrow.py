#!/usr/bin/env python3
"""
R29 Part 3(c): the row of the cover in C' = (<b_T, b_U>), by OWN brute force (R29_lib.Gram; no C kernel), exact from the
lowest exponent up to q^2, against EVERY class of the family.
  h = 1:  E_U(1) = [q^1] C'_{Uc}      (from (26.6): C'(-t)^{-1} = I + C_1 t + (C_1^2 - C_2) t^2 + ...)
  h = 2:  E_U(2) = (C_1^2)_{Uc} - [q^2] C'_{Uc}; the first term needs the rows of the neighbours (R29_h2.py).
Also run on the small cases with 26's families (cover = the whole cover state) as a control (21 for sl_6 w3, 26 for D_5 w5).
    python3 R29_coverrow.py CASE FAMILY COVER [OTHER ...]       (COVER, OTHER = class indices)
"""
import sys, os, time, json
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import numpy as np
from R29_lib import Case, Gram, load_family, lau_mul_series

T0 = time.time()
def log(*a):
    import resource
    print("[%7.1fs]" % (time.time() - T0), *a, "{%.2f GB}" % (resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**30), flush=True)

name, fampath = sys.argv[1], sys.argv[2]
rows = [int(x) for x in sys.argv[3:]]
case = Case(name)
fam, kind = load_family(case, fampath)
G = Gram(case, maxdeg=6)
OFF = G.OFF
states = sorted(set(s for b in fam for s in b))
log(name, "classes", len(fam), "states", len(states))
out = {}
for c in rows:
    bc = fam[c]
    Kc = max(abs(k) for r in bc.values() for k in r)
    # <m_t, b_c> for every state t, exact to q^{6 - Kc}
    col = {}
    for i, t in enumerate(states):
        acc = np.zeros(G.maxdeg - OFF + 1, dtype=np.int64)
        for s, rs in bc.items():
            acc += lau_mul_series(rs, np.array(G.series(t, s), dtype=np.int64), OFF, G.maxdeg)
        col[t] = acc
        if i % 5000 == 0:
            log("  cover %d: state %d/%d" % (c, i, len(states)))
    R = {}
    bad = []
    for U, bU in enumerate(fam):
        KU = max(abs(k) for r in bU.values() for k in r)
        tot = np.zeros(G.maxdeg - OFF + 1, dtype=np.int64)
        for t, rt in bU.items():
            tot += lau_mul_series(rt, col[t], OFF, G.maxdeg)
        hi = G.maxdeg - Kc - KU
        assert hi >= 2
        low = [e for e in range(OFF, 1) if tot[e - OFF]]
        q0, q1, q2 = int(tot[-OFF]), int(tot[1 - OFF]), int(tot[2 - OFF])
        neg = [e for e in range(OFF, 0) if tot[e - OFF]]
        if neg or q0 != (1 if U == c else 0) or q1 < 0 or q2 < 0:
            bad.append((U, neg, q0))
        if q1 or q2 or U == c:
            R[U] = (q0, q1, q2)
    arrows = {U: v[1] for U, v in R.items() if v[1]}
    log("ROW of %d (%s): [q^<0] = 0 and [q^0] = delta for all %d classes: %s (violations %s)" % (
        c, kind[c], len(fam), not bad, bad[:5]))
    log("   h=1: arrows at %d: %d classes, total [q^1] = %d, max entry %d" % (
        c, len(arrows), sum(arrows.values()), max(arrows.values()) if arrows else 0))
    log("   [q^1]C'_cc = %d, [q^2]C'_cc = %d, sum_U [q^2]C'_Uc = %d (U != c: %d)" % (
        R[c][1], R[c][2], sum(v[2] for v in R.values()), sum(v[2] for U, v in R.items() if U != c)))
    log("   Ext^2(L_c... ) diagonal check: #arrows(c) - [q^2]C'_cc = %d" % (sum(arrows.values()) - R[c][2]))
    out[c] = {"arrows": arrows, "q2": {U: v[2] for U, v in R.items() if v[2]}, "q1cc": R[c][1]}
os.makedirs(os.path.join(HERE, "R29_data"), exist_ok=True)
json.dump({str(k): {"arrows": {str(a): b for a, b in v["arrows"].items()}, "q2": {str(a): b for a, b in v["q2"].items()}}
           for k, v in out.items()}, open(os.path.join(HERE, "R29_data/coverrow_%s.json" % name), "w"))
log("done")
