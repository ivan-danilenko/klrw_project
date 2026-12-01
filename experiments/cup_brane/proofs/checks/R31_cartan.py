#!/usr/bin/env python3
"""
R31 -- the Cartan matrix C' up to q^3 from R26b's own series code (R26b_comb.Comb.Cprime; nothing from 26_* / 31_*),
compared with the referee's own data:
  [q^0]C' = identity;  {[q^1]C' = 1} = the arrow pairs of the stored complex, [q^1] <= 1;
  [q^2]C'_TV = dim B_2(T,V) = rank of the 2-path products (R31_data/rel_CASE.json.gz);
  [q^3]C'_TW = dim A_3(T,W) of the quadratic algebra (R31_data/dimA3_CASE.json.gz, written by R31_ruleg.py), and no pair
  with [q^3]C' != 0 without a 3-path.
All pairs of types (exact integers).

    python3 R31_cartan.py CASE
"""
import os
import sys
import json
import gzip
from collections import Counter

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from R26b_comb import Comb, parse_state  # noqa: E402
from R31_lib import CASES, log  # noqa: E402


def main():
    case = sys.argv[1]
    ct = CASES[case][4]
    terms = json.load(open(os.path.join(HERE, "26_data", "terms_%s.json" % case)))
    combos = [[(parse_state(s), int(c)) for s, c in t["combination"]] for t in terms["types"]]
    nT = len(combos)
    comb = Comb(*ct)
    cache = {}

    def G(s, t):
        k = (s, t)
        if k not in cache:
            cache[k] = comb.G(s, t, 3)
        return cache[k]

    def Cp(A, B):
        out = Counter()
        multi = len(combos[A]) > 1 or len(combos[B]) > 1
        for s, a in combos[A]:
            for t, b in combos[B]:
                for k, v in (G(s, t) if multi else comb.G(s, t, 3)).items():
                    out[k] += a * b * v
        return out
    with gzip.open(os.path.join(HERE, "R31_data", "rel_%s.json.gz" % case), "rt") as f:
        d = json.load(f)
    arrows = set(tuple(x) for x in d["arrows"])
    mids = {tuple(int(x) for x in k.split(",")): v for k, v in d["mids"].items()}
    dimR = {tuple(int(x) for x in k.split(",")): len(v) for k, v in d["rel"].items()}
    b2 = {k: len(mids[k]) - dimR[k] for k in mids}
    A3 = {tuple(int(x) for x in k.split(",")): v for k, v in
          json.load(gzip.open(os.path.join(HERE, "R31_data", "dimA3_%s.json.gz" % case), "rt")).items()}
    if "--control" in sys.argv:
        k0 = sorted(A3)[len(A3) // 2]
        A3[k0] += 1                      # planted error: one dim A_3 off by one
        b2[sorted(b2)[len(b2) // 3]] += 1  # planted error: one rank off by one
        log("CONTROL: dim A_3 at %s and one rank perturbed by +1" % (k0,))
    bad = Counter()
    tot = Counter()
    for T in range(nT):
        for W in range(nT):
            c = Cp(T, W)
            if any(k < 0 and v for k, v in c.items()):
                bad["negative powers"] += 1
            if c.get(0, 0) != (1 if T == W else 0):
                bad["[q^0] != delta"] += 1
            c1, c2, c3 = c.get(1, 0), c.get(2, 0), c.get(3, 0)
            tot[1] += c1
            tot[2] += c2
            tot[3] += c3
            if c1 > 1 or (c1 == 1) != ((T, W) in arrows):
                bad["[q^1] vs arrows"] += 1
            if c2 != b2.get((T, W), 0):
                bad["[q^2] != rank of 2-paths"] += 1
            if (T, W) in A3:
                if c3 != A3[(T, W)]:
                    bad["[q^3] != dim A_3"] += 1
            elif c3:
                bad["[q^3] != 0 without a 3-path"] += 1
        if T % 50 == 0:
            log("   %d / %d rows; failures %s" % (T, nT, dict(bad)))
    log("RESULT %s: %d types, %d pairs; sums [q^1] %d, [q^2] %d, [q^3] %d; failures %s" % (
        case, nT, nT * nT, tot[1], tot[2], tot[3], dict(bad)))


if __name__ == "__main__":
    main()
