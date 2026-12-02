#!/usr/bin/env python3
"""
34 -- the graded Cartan matrix C' modulo q^4 from the states alone (products-free input of front 34).

Uses R26b's combinatorial series code (R26b_comb.Comb.G: 26 Lemma 26.1, G_st = q^{N_s+N_t} sum_w q^{deg psi_w} /
((1-q^2)^n R_s(q^2) R_t(q^2)), low coefficients), imported read-only, and the type list 26_data/terms_CASE.json
(each type = an integer combination of states: whole types one state, complement types several).  No KLRW product,
no stored relation, no part file is read.

C'_{TW} is symmetric (a bijection s -> t and its inverse invert the same pairs of strands), so only T <= W is computed.
Output 34_data/cartan_CASE.json.gz:
  ntypes, whole (flags), arrows (all (T,W) with [q^1] = 1, both directions), c2 {"T,W": [q^2]} (non-zero, both
  directions), c3 {"T,W": [q^3]} (non-zero, both directions), checks (q^0 = delta, no negative powers, [q^1] <= 1).

    python3 34_cartan.py CASE
"""
import os
import sys
import json
import gzip
import time
from collections import Counter

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from R26b_comb import Comb, parse_state  # noqa: E402

CT = {"A3_w2": ("A", 3), "A4_w2": ("A", 4), "A5_w2": ("A", 5), "A5_w3": ("A", 5), "D4_w1": ("D", 4),
      "D5_w1": ("D", 5), "D5_w5": ("D", 5)}
T0 = time.time()


def log(*a):
    print("[%7.1fs]" % (time.time() - T0), *a, flush=True)


def main():
    case = sys.argv[1]
    terms = json.load(open(os.path.join(HERE, "26_data", "terms_%s.json" % case)))
    combos = [[(parse_state(s), int(c)) for s, c in t["combination"]] for t in terms["types"]]
    whole = [bool(t["member"]) for t in terms["types"]]
    n = len(combos)
    comb = Comb(*CT[case])
    log("%s: %d types (%d whole, %d complements)" % (case, n, sum(whole), n - sum(whole)))
    cache = {}

    def G(s, t):
        k = (s, t)
        if k not in cache:
            cache[k] = comb.G(s, t, 3)
        return cache[k]
    bad = Counter()
    arrows, c2, c3 = [], {}, {}
    for T in range(n):
        for W in range(T, n):
            multi = len(combos[T]) > 1 or len(combos[W]) > 1
            out = Counter()
            for s, a in combos[T]:
                for t, b in combos[W]:
                    for k, v in (G(s, t) if multi else comb.G(s, t, 3)).items():
                        out[k] += a * b * v
            if any(k < 0 and v for k, v in out.items()):
                bad["negative powers"] += 1
            if out.get(0, 0) != (1 if T == W else 0):
                bad["[q^0] != delta"] += 1
            v1, v2, v3 = out.get(1, 0), out.get(2, 0), out.get(3, 0)
            if v1 not in (0, 1):
                bad["[q^1] not in {0,1}"] += 1
            if v1 == 1:
                arrows.append((T, W))
                if W != T:
                    arrows.append((W, T))
            if v2:
                c2["%d,%d" % (T, W)] = v2
                c2["%d,%d" % (W, T)] = v2
            if v3:
                c3["%d,%d" % (T, W)] = v3
                c3["%d,%d" % (W, T)] = v3
        if T % 100 == 0:
            log("   row %d / %d; arrows %d; checks failed %s" % (T, n, len(arrows), dict(bad)))
    arrows.sort()
    os.makedirs(os.path.join(HERE, "34_data"), exist_ok=True)
    with gzip.open(os.path.join(HERE, "34_data", "cartan_%s.json.gz" % case), "wt") as f:
        json.dump(dict(case=case, ntypes=n, whole=whole, arrows=arrows, c2=c2, c3=c3, checks=dict(bad)), f)
    log("RESULT %s: %d types, arrows %d, sum [q^2] %d (pairs %d), sum [q^3] %d (pairs %d); checks failed %s" % (
        case, n, len(arrows), sum(c2.values()), len(c2), sum(c3.values()), len(c3), dict(bad)))


if __name__ == "__main__":
    main()
