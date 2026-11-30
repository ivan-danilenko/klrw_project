#!/usr/bin/env python3
"""
R26 -- referee: two small counterexample searches (pure python3 + numpy; R26_gst.py only).
 (1) Thm 26.5 Remark (iii): commutation classes of whole states whose members have different run patterns / H_loc values /
     wholeness, and whether the lexicographic normal form of each whole class is whole.
 (2) Lemma 26.4, second clause: pairs (s, t) with min_w(deg psi_w + N_s + N_t) <= 0 but [q^0] G_st = 0 (odd parity), and the
     constancy of the parity of deg psi_w over the bijections s -> t.

    python3 R26_misc.py
"""
import sys
import os
import random
import importlib
from collections import defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
R = importlib.import_module("R26_gst")
T = importlib.import_module("R26_thresh")
log = R.log


def main():
    for nm in ["D4_w1", "A5_w2", "D5_w1"]:
        case = R.Case(nm)
        B = R.block_states(case)
        X = R.Deg(case).self_degrees(B)
        whole = set(s for i, s in enumerate(B) if R.q0_from_degs(case, s, s, list(X[i]))[0] == 1)
        cls = defaultdict(list)
        for s in B:
            cls[R.foata(case, s)].append(s)
        n = mixed = runvar = hlvar = lexbad = 0
        ex = None
        for v in cls.values():
            w = [s for s in v if s in whole]
            if not w:
                continue
            n += 1
            if len(w) < len(v):
                mixed += 1
                if ex is None:
                    ex = (case.fmt(w[0]), case.fmt([s for s in v if s not in whole][0]))
            if len(set(R.runpat(s) for s in v)) > 1:
                runvar += 1
            if len(set(T.hloc_closed(case, list(s), final=True) for s in v)) > 1:
                hlvar += 1
            if T.lexnf(case, v[0]) not in whole:
                lexbad += 1
        log("(1) %s: commutation classes containing a whole state %d; containing also non-whole states %d; run pattern varies %d;"
            " H_loc varies %d; lexicographic normal form not whole %d; example (whole, commutation-equivalent non-whole) %s" % (
                nm, n, mixed, runvar, hlvar, lexbad, ex))
    case = R.Case("D4_w1")
    B = R.block_states(case)
    rnd = random.Random(3)
    A, C = rnd.sample(B, 300), rnd.sample(B, 300)
    X = R.Deg(case).pair_degrees(A, C)
    cnt = 0
    par = True
    ex = None
    for i in range(300):
        for j in range(300):
            degs = list(X[i, j])
            if len(set(d % 2 for d in degs)) > 1:
                par = False
            v, lo = R.q0_from_degs(case, A[i], C[j], degs)
            if lo <= 0 and v == 0:
                cnt += 1
                if ex is None:
                    ex = (case.fmt(A[i]), case.fmt(C[j]), int(lo))
    log("(2) D4_w1, 90000 random pairs: parity of deg psi_w constant over bijections: %s; pairs with min <= 0 but [q^0]G = 0: "
        "%d; example %s" % (par, cnt, ex))


if __name__ == "__main__":
    main()
