#!/usr/bin/env python3
"""
R31 -- dim A_3(T,W) of the quadratic algebra A = T(V)/(R) at every pair joined by 3-paths, exactly over Q (Fractions),
from R31_data/rel_CASE.json.gz (own relations); written to R31_data/dimA3_CASE.json.gz for R31_cartan.py.
(R31_ruleg.py writes the same file as a by-product; this is the stand-alone version for the cases without a Rule-G run.)

    python3 R31_cubic.py CASE
"""
import os
import sys
import json
import gzip
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from R31_lib import log  # noqa: E402
from R31_ruleg import build, iter_pairs  # noqa: E402


def main():
    case = sys.argv[1]
    arrows, mids, Rel, bits = build(case)
    c3 = {}
    n3 = 0
    for p in iter_pairs(arrows, Rel, bits):
        c3["%d,%d" % (p.T, p.W)] = p.c3
        n3 += p.paths
        if len(c3) % 50000 == 0:
            log("   %d pairs" % len(c3))
    json.dump(c3, gzip.open(os.path.join(HERE, "R31_data", "dimA3_%s.json.gz" % case), "wt"))
    log("RESULT %s: pairs joined by 3-paths %d, 3-paths %d, sum dim A_3 %d" % (case, len(c3), n3, sum(c3.values())))


if __name__ == "__main__":
    main()
