#!/usr/bin/env python3
"""
R29 Part 3(a): is the cover state s_c = W_omega w W_omega* whole?  [q^0] G_{s_c s_c} by brute force over all
self-bijections (own code, R29_lib.Gram; no C kernel), for every case; s_c built here from a reduced path omega -> w0 omega
in V(omega) (first admissible colour at each step), and also for the state printed in 29 §4.9.
Also: lowest exponent of G_{s_c s_c}; and for D6_w6 the decomposition data of m_{s_c} against 29's classes 17033, 32805.
    python3 R29_selfpair.py
"""
import sys, time, gzip, json
sys.path.insert(0, __import__("os").path.dirname(__file__))
from R29_lib import Case, Gram, Minuscule, class_pair, load_family

T0 = time.time()
def log(*a): print("[%6.1fs]" % (time.time() - T0), *a, flush=True)

def cover_state(case):
    V = case.V1
    g = [0] * case.n
    w = []
    while tuple(g) != case.nu:
        for i in range(1, case.n + 1):
            if V.pair(tuple(g), i) == 1:
                g[i - 1] += 1; w.append(i); break
        else:
            raise RuntimeError
    return (case.reds[0],) + tuple(w) + (case.reds[1],)

GIVEN = {"D6_w6": "W6 6 4 3 2 1 5 4 3 2 6 4 3 5 4 6 W6", "E6_w1": "W1 1 3 4 2 5 4 3 1 6 5 4 2 3 4 5 6 W6",
         "A7_w4": "W4 4 3 2 1 5 4 3 2 6 5 4 3 7 6 5 4 W4"}
for name in ["A3_w2", "D4_w1", "A4_w2", "A5_w2", "D5_w1", "D6_w1", "A5_w3", "A6_w3", "D5_w5", "D6_w6", "E6_w1", "A7_w4"]:
    case = Case(name)
    G = Gram(case, maxdeg=4)
    for lab, s in [("own", cover_state(case))] + ([("29", case.parse(GIVEN[name]))] if name in GIVEN else []):
        ser = G.series(s, s)
        low = next(e for e in range(G.OFF, G.maxdeg + 1) if ser[e - G.OFF])
        log("%-6s %-4s s_c = %-45s bijections %6d  lowest exp %d  [q^0..q^4] G = %s" % (
            name, lab, case.fmt(s), G.B, low, [int(ser[e - G.OFF]) for e in range(0, 5)]))
