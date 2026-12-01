#!/usr/bin/env python3
"""
29 -- (F1) for the classes of a family beyond the first n0 (the new ones), against EVERY class of the family:
  [q^e] <b_T, b_U> = 0 for e < 0,  [q^0] <b_T, b_U> = delta_TU,  [q^e] <b_T, b_U> >= 0 for 1 <= e <= emax.
Exact (series of Lemma 26.1 by 26's C kernel; classes with Laurent coefficients allowed).  Also prints, per new class,
the number of arrows ([q^1] entries) and of degree-2 entries.

    python3 29_cert.py CASE --family PATH --n0 N [--emax 2] [--emin -4] [--out PATH]
"""
import os
import sys
import gzip
import json
import importlib
from collections import Counter

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
W = importlib.import_module("26_whole")
FM = importlib.import_module("29_fam")
log = FM.log


def rows_of(F, U, emin, emax):
    b = F.classes[U]
    sts = list(b)
    pos = {s: i for i, s in enumerate(sts)}
    jm = max(abs(j) for p in b.values() for j in p)
    lo, hi = emin - jm, emax + jm
    mats, low, _ = F.series(sts, lo, hi)
    out = {}
    for e in range(emin, emax + 1):
        acc = None
        for st, p in b.items():
            for j, x in p.items():
                r = mats[e - j - lo].getrow(pos[st])
                acc = x * r if acc is None else acc + x * r
        acc = acc.tocoo()
        out[e] = {int(T): int(v) for T, v in zip(acc.col, acc.data) if v}
    return out


def main():
    a = sys.argv[1:]
    name = a[0]
    case = W.Case(name)
    fam, kind = FM.load_canonfast(case, a[a.index("--family") + 1])
    n0 = int(a[a.index("--n0") + 1])
    emax = int(a[a.index("--emax") + 1]) if "--emax" in a else 2
    emin = int(a[a.index("--emin") + 1]) if "--emin" in a else -4
    F = FM.Family(case, fam)
    log("%s: %d classes (%s); checking the %d classes beyond %d against all, degrees %d..%d" % (
        name, len(fam), dict(Counter(kind)), len(fam) - n0, n0, emin, emax))
    bad = 0
    res = []
    for U in range(n0, len(fam)):
        r = rows_of(F, U, emin, emax)
        neg = {e: v for e, v in r.items() if e < 0 and v}
        d0 = r[0]
        ok0 = d0 == {U: 1}
        okpos = all(x >= 0 for e in range(1, emax + 1) for x in r[e].values())
        sym_self = True
        ok = (not neg) and ok0 and okpos
        bad += not ok
        res.append(dict(U=U, kind=kind[U], ok=ok, negative=bool(neg), q0=sorted(d0.items()), arrows=len(r.get(1, {})),
                        deg2=len(r.get(2, {})), self_series=[r[e].get(U, 0) for e in range(emin, emax + 1)]))
        log("class %d (%s): %s; [q^0] row %s; arrows %d; degree-2 entries %d; <b_U,b_U> in degrees %d..%d: %s" % (
            U, kind[U], "OK" if ok else "FAIL", sorted(d0.items())[:4], len(r.get(1, {})), len(r.get(2, {})), emin, emax,
            [r[e].get(U, 0) for e in range(emin, emax + 1)]))
    log("RESULT (F1) for %d new classes: %d failures" % (len(fam) - n0, bad))
    if "--out" in a:
        json.dump(res, open(a[a.index("--out") + 1], "w"))


if __name__ == "__main__":
    main()
