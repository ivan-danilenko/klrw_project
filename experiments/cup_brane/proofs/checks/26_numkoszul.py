#!/usr/bin/env python3
"""
26 -- numerical Koszulity test of the regraded basic algebra B' from the combinatorial Cartan matrix (pure numpy).

If B' (non-negatively graded, B'_0 semisimple: positivity) is Koszul, every simple L_V has a linear resolution and, by
Lemma 26.6 applied to L_V, the V-th column of C'(-t)^{-1} is the Ext series of L_V: a polynomial with non-negative integer
coefficients.  So "all entries of C'(-t)^{-1} lie in Z_{>=0}[t] (up to degree hmax)" is a NECESSARY condition for Koszulity
(numerical Koszulity; it is also necessary for the weaker statement "every simple has a linear minimal resolution").
Reported: negative coefficients among all entries up to t^hmax, and the largest degree reached.

    python3 26_numkoszul.py CASE [--hmax H]
"""
import sys
import os
import json
import time
import importlib

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
W = importlib.import_module("26_whole")
TM = importlib.import_module("26_terms")
T0 = time.time()


def log(*a):
    print("[%7.1fs]" % (time.time() - T0), *a, flush=True)


def main():
    a = sys.argv[1:]
    name = a[0]
    case = W.Case(name)
    N = len(TM.heap_word(case))
    hmax = int(a[a.index("--hmax") + 1]) if "--hmax" in a else 2 * N + 2
    terms = json.load(open(os.path.join(HERE, "26_data", "terms_%s.json" % name)))
    combos = [{case.parse(s): int(co) for s, co in t["combination"]} for t in terms["types"]]
    nT = len(combos)
    states = sorted(set(s for cb in combos for s in cb))
    sidx = {s: i for i, s in enumerate(states)}
    PR = TM.Pairing(case)
    e0, G = PR.series(states, states, hmax)
    assert e0 >= 0
    Cm = np.zeros((len(states), nT))
    for U, cb in enumerate(combos):
        for s, co in cb.items():
            Cm[sidx[s], U] += co
    Q = [np.rint(Cm.T @ G[:, :, d - e0].astype(np.float64) @ Cm) if d >= e0 else np.zeros((nT, nT)) for d in range(hmax + 1)]
    assert (Q[0] == np.eye(nT)).all()
    X = [np.eye(nT)]
    neg = 0
    maxdeg = 0
    for d in range(1, hmax + 1):
        acc = np.zeros((nT, nT))
        for j in range(1, d + 1):
            if Q[j].any():
                acc += Q[j] @ X[d - j]
        X.append(-acc)
        E = X[d] * ((-1) ** d)            # coefficient of t^d in C'(-t)^{-1}
        neg += int((E < -0.5).sum())
        if (np.abs(E) > 0.5).any():
            maxdeg = d
        assert np.abs(E).max() < 2 ** 50
    log("%s: %d types; entries of C'(-t)^{-1} up to t^%d: negative coefficients %d; highest non-zero degree %d (2N = %d); "
        "total sum over all columns %d" % (name, nT, hmax, neg, maxdeg, 2 * N,
                                            int(sum(((-1) ** d) * X[d].sum() for d in range(hmax + 1)))))


if __name__ == "__main__":
    main()
