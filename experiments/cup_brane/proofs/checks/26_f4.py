#!/usr/bin/env python3
"""
26 (round 2) -- hypotheses (F1) in degrees <= 1 and (F4) of Theorem 26.12 for a family of types given by combinations of
states (whole classes 26_data/iso_CASE.json.gz + complements 26_data/canonfast_CASE.json.gz), with the C kernel:
C'_{TU}(q) = sum_{s,t} M[s,T] M[t,U] G_{st}(q) in degrees <= 1 (all pairs whose edge bound allows an exponent <= 1, then
exact).  Checks: no negative degree, C'_0 = I, [q^1]C' symmetric with entries <= 1, and the number of connected components
of the arrow quiver.  Pure python3 + C; no KLRW product.

    python3 26_f4.py CASE [--types canonfast|whole] [--threads 2]
"""
import os
import sys
import time
import importlib
from collections import defaultdict

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
W = importlib.import_module("26_whole")
KM = importlib.import_module("26_kern")
TH = importlib.import_module("26_thresh")
T0 = time.time()


def log(*a):
    print("[%7.1fs]" % (time.time() - T0), *a, flush=True)


def main():
    a = sys.argv[1:]
    name = a[0]
    which = a[a.index("--types") + 1] if "--types" in a else "canonfast"
    threads = int(a[a.index("--threads") + 1]) if "--threads" in a else 2
    case = W.Case(name)
    known, combos, src = TH.load_types(case, name, which)
    nT = len(combos)
    states = sorted(set(s for cb in combos for s in cb), key=lambda s: (s not in set(known), s))
    sidx = {s: i for i, s in enumerate(states)}
    nS = len(states)
    byS = defaultdict(list)                 # state -> [(type, coefficient)]
    for U, cb in enumerate(combos):
        for s, c in cb.items():
            byS[sidx[s]].append((U, c))
    KN = KM.Kernel(case, threads=threads)
    enc = KN.encode(states)
    wid = KN.wids(enc)
    sh = enc[2]
    EO = 8
    C = defaultdict(lambda: np.zeros(EO + 2, dtype=np.int64))      # (T, U) -> coefficients of q^{-EO..1}
    npairs = 0
    lowest_state = 10 ** 6
    rb = max(1, 300000 // nS)
    for r0 in range(0, nS, rb):
        r1 = min(nS, r0 + rb)
        fi, fj = KN.filt(wid[r0:r1], wid, sh[r0:r1], sh, 1, rows_per_call=max(1, rb // 4))
        if not len(fi):
            continue
        I = (fi + r0).astype(np.int32)
        J = fj.astype(np.int32)
        low, ser = KN.series(states, enc, (I, J), 1, eoff=-EO)
        assert (low >= -EO).all()
        live = np.nonzero(low <= 1)[0]
        npairs += len(live)
        if len(live):
            lowest_state = min(lowest_state, int(low[live].min()))
        for k in live:
            i, j = int(I[k]), int(J[k])
            v = ser[k, :EO + 2]
            for (T, cT) in byS[i]:
                for (U, cU) in byS[j]:
                    C[(T, U)] += cT * cU * v
        if (r0 // rb) % 20 == 19:
            log("   rows %d / %d: %d live pairs so far" % (r1, nS, npairs))
    neg = sum(1 for v in C.values() if v[:EO].any())
    diag_ok = all(C[(T, T)][EO] == 1 for T in range(nT))
    off0 = sum(1 for (T, U), v in C.items() if T != U and v[EO] != 0)
    arrows = {(T, U): int(v[EO + 1]) for (T, U), v in C.items() if T != U and v[EO + 1] != 0}
    sym = all(arrows.get((U, T)) == x for (T, U), x in arrows.items())
    mx = max(arrows.values()) if arrows else 0
    uf = W.UF(nT)
    for (T, U) in arrows:
        uf.union(T, U)
    ncomp = len(set(uf.find(i) for i in range(nT)))
    indeg, outdeg = np.zeros(nT, dtype=np.int64), np.zeros(nT, dtype=np.int64)
    for (T, U) in arrows:
        outdeg[T] += 1
        indeg[U] += 1
    log("2-paths (products needed for B_2): %d; max in/out degree %d/%d" % (int((indeg * outdeg).sum()), int(indeg.max()),
                                                                         int(outdeg.max())))
    import gzip, json
    with gzip.open(os.path.join(HERE, "26_data", "arrows_%s.json.gz" % name), "wt") as fh:
        json.dump(dict(case=name, ntypes=nT, types_file=which, arrows=sorted([int(T), int(U)] for (T, U) in arrows)), fh)
    log("%s: %d types (%d whole), %d states, %d state pairs with exponent <= 1 (lowest state-pair exponent %d)" % (
        name, nT, len(known), nS, npairs, lowest_state))
    log("RESULT (F1) to degree 1: type pairs with a negative-degree coefficient %d; C'_0 diagonal = 1: %s; off-diagonal "
        "[q^0] != 0: %d; arrows %d, symmetric %s, max [q^1]C' %d; (F4) connected components of the arrow quiver: %d" % (
            neg, diag_ok, off0, len(arrows), sym, mx, ncomp))


if __name__ == "__main__":
    main()
