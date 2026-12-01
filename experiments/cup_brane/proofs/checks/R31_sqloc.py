#!/usr/bin/env python3
"""
R31 -- where do the SQ- / CIR+ obstructions of 31 §3.2 live?  (sl_6 w3, D_5 w5; from R31_data/rel_CASE.json.gz)
  * SQ- restricted to squares with four whole corners / squares touching a complement (31's sub-claims);
  * SQ- restricted to squares none of whose corners carries a run of length 3 (an NH_3 divided power) -- does the
    obstruction need the triple runs?
  * the stored witnesses (R31_data/signs_CASE.json) printed with the states of their types.

    python3 R31_sqloc.py CASE
"""
import os
import sys
import json
from collections import Counter

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from R31_lib import log  # noqa: E402
from R31_signs import load, blocks  # noqa: E402


def runs3(state):
    toks = [t for t in state.split()]
    for i in range(len(toks) - 2):
        if toks[i] == toks[i + 1] == toks[i + 2] and not toks[i].startswith("W"):
            return True
    return False


def main():
    case = sys.argv[1]
    d, arrows, mids, rel = load(case)
    terms = json.load(open(os.path.join(HERE, "26_data", "terms_%s.json" % case)))
    types = terms["types"]
    whole = {i for i, t in enumerate(types) if t["member"]}
    state = {i: (t["member"] or t["combination"][0][0]) for i, t in enumerate(types)}
    trip = {i for i in whole if runs3(state[i])}
    aidx = {x: i for i, x in enumerate(arrows)}
    na = len(arrows)
    sq, circ, par = blocks(mids, rel)

    def solv(F):
        piv = {}
        bad = 0
        for (T, V, Ua, Ub, rhs) in F:
            row = 0
            for e in ((T, Ua), (Ua, V), (T, Ub), (Ub, V)):
                row ^= 1 << aidx[e]
            row |= rhs << na
            while True:
                m = row & ((1 << na) - 1)
                if not m:
                    bad += 1 if row else 0
                    break
                h = m.bit_length() - 1
                if h in piv:
                    row ^= piv[h]
                else:
                    piv[h] = row
                    break
        return bad
    F = [(T, V, Ua, Ub, 0 if s == -1 else 1) for (T, V), (Ua, Ub, s) in sq.items()]
    for name, pred in [("four whole corners", lambda c: all(x in whole for x in c)),
                       ("touching a complement", lambda c: any(x not in whole for x in c)),
                       ("four whole corners, no run of length 3", lambda c: all(x in whole and x not in trip for x in c)),
                       ("some corner with a run of length 3", lambda c: any(x in trip for x in c))]:
        Fs = [f for f in F if pred(f[:4])]
        log("%s SQ- on squares with %s: %d squares, inconsistent rows %d" % (case, name, len(Fs), solv(Fs)))
    w = json.load(open(os.path.join(HERE, "R31_data", "signs_%s.json" % case)))
    for kind in ("CIR+", "SQ-"):
        mw = w.get(kind, {}).get("min_witness")
        if not mw:
            continue
        cnt = Counter()
        for (T, V, Ua, Ub, rhs) in mw:
            for x in (T, V, Ua, Ub):
                cnt["whole" if x in whole else "complement"] += 1
                if x in trip:
                    cnt["run of 3"] += 1
        log("%s witness: %d faces, odd rhs sum %d; corner kinds %s" % (kind, len(mw), sum(f[4] for f in mw), dict(cnt)))
        if len(mw) <= 14:
            for (T, V, Ua, Ub, rhs) in mw:
                r = rel[(T, V)][0] if (T, V) in circ else None
                log("   %d [%s] -> {%d [%s], %d [%s]} -> %d [%s]  wrong sign %d  %s" % (
                    T, state[T], Ua, state[Ua], Ub, state[Ub], V, state[V], rhs,
                    ("circuit coefficients " + str({U: str(c) for U, c in sorted(circ[(T, V)].items())}))
                    if (T, V) in circ else ("square sigma %s" % sq[(T, V)][2])))


if __name__ == "__main__":
    main()
