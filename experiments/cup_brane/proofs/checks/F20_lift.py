"""
F20 -- fixer of 20 (post-referee, R20 point R1).  The per-vertex lift of 20 section 6 run DIRECTLY over the polynomial
ring Q[r,t,u] (mode "formal": unknowns = complete degree pieces in the exact multidegree, non-negative parameter
exponents only) on a WHOLE stored brane, from the stored first-order generators G_km(0 -> 0) = lambda rho_p only
(12's lambda, as stored).  Uses 20's own Lifter (20_lift.py, unchanged): a second implementation next to the referee's
R20_lift.py --modes formal.

Checks (all exact, over Q[r,t,u], klrw products, no specialisation):
  * D^2 = 0 on every pair J_m < J_k, every source vertex (15_load.massey_defect, via 20_lift.check_poly);
  * the first-order generators of the result are the stored ones (by construction; re-checked);
  * negative control: one coefficient of one component doubled -> the defect is detected (the pairs that contain the
    perturbed component are re-checked).
Writes nothing to 20_data/ (log only, to stdout).

    sage -python F20_lift.py 15_data/brane_D4_w3.json
"""
import os
import sys
import time
import random
import importlib

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
LI = importlib.import_module("20_lift")
LD = importlib.import_module("15_load")
L = importlib.import_module("20_lib")
log = L.log


def main():
    path = sys.argv[1]
    tag = os.path.basename(path).replace(".json", "").replace("brane_", "")
    t0 = time.time()
    LF = LI.Lifter(path, "formal")
    B = LF.B
    log("== %s: per-vertex lift DIRECTLY over Q[r,t,u] from the stored generators (12's lambda)" % tag)
    try:
        T = LF.run()
    except RuntimeError as e:
        log("LIFT FAILED over Q[r,t,u]: %s [%.0fs, %s]" % (e, time.time() - t0, dict(LF.stats)))
        log("DONE")
        return
    log("local systems: %s; time %.0fs" % (dict(LF.stats), T))
    # first-order generators unchanged
    same = all(LF.g[(k, m)][frozenset()][frozenset()] == B.g[(k, m)][frozenset()][frozenset()]
               for (k, m) in B.g if len(B.ideal[k] - B.ideal[m]) == 1)
    log("first-order generators G(0->0) of the lift = the stored ones: %s" % same)
    t1 = time.time()
    nb = LI.check_poly(LF, LF.g)
    log("D^2 = 0 EXACTLY over Q[r,t,u] (every pair, every source): %s (%d defects) [%.0fs]" % (nb == 0, nb, time.time() - t1))
    # negative control
    keys = [(km, U, U2) for km, G in LF.g.items() for U, r in G.items() for U2 in r]
    km, U, U2 = random.Random(5).choice(keys)
    g2 = {a: {u: dict(r) for u, r in G.items()} for a, G in LF.g.items()}
    x = g2[km][U][U2]
    b, cf = list(x)[0]
    g2[km][U][U2] = x + LF.K.term(b, cf)
    nbad = 0
    for k in B.ideal:
        for m in B.ideal:
            if not B.ideal[m] < B.ideal[k]:
                continue
            mids = [l for l in B.ideal if B.ideal[m] < B.ideal[l] < B.ideal[k] and (k, l) in g2 and (l, m) in g2]
            if (k, m) != km and km not in [(k, l) for l in mids] + [(l, m) for l in mids]:
                continue
            bad = LD.massey_defect(LF.ctx, B.env[k], B.env[m], g2.get((k, m), {}),
                                   [(g2[(k, l)], g2[(l, m)]) for l in mids])
            nbad += len(bad)
    log("negative control (one coefficient of S_%d -> S_%d at source %s doubled): %s (%d defects)" % (
        km[0], km[1], sorted(U), "detected" if nbad else "NOT detected", nbad))
    nterms = {"%d->%d" % kk: sum(len(list(y)) for r in G.values() for y in r.values()) for kk, G in sorted(LF.g.items())}
    log("terms per component: %s" % nterms)
    log("total %.0fs" % (time.time() - t0))
    log("DONE")


if __name__ == "__main__":
    main()
