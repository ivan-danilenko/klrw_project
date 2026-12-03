#!/usr/bin/env python3
"""
36 -- step 2: the graded Cartan matrix C' modulo q^4 from the states alone.  COPY of 34_cartan.py (front 34, 2026-12-02
09:33, SHA-256 prefix 5930c5b2001024a5) with the cases D6_w1, A6_w3 added and the output in 36_data; plus the checks
(F1) low part ([q^0] = delta, no negative powers), (F4) connectivity of the arrow quiver, [q^1] <= 1 (F5, first half).

Uses R26b's combinatorial series code (R26b_comb.Comb.G: 26 Lemma 26.1), imported read-only, and 36_data/types_CASE
(26's states).  No KLRW product.  C' is symmetric (Lemma 26.1), so only T <= W is computed.
Output 36_data/cartan_CASE.json.gz in 34's format: ntypes, whole, arrows, c2, c3, checks.

    python3 36_cartan.py CASE
"""
import os
import sys
import json
import gzip
import time
from collections import Counter, deque

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from R26b_comb import Comb, parse_state  # noqa: E402
import importlib  # noqa: E402
X = importlib.import_module("36_lib")
log = X.log


def main():
    case = sys.argv[1]
    ty = X.jload(os.path.join(X.DATA, "types_%s.json.gz" % case))
    tl = X.jload(os.path.join(HERE, "26_data", "terms_%s.json" % case))
    combos = [[(parse_state(s), int(c)) for s, c in t["combination"]] for t in tl["types"]]
    whole = [bool(t["member"]) for t in tl["types"]]
    assert whole == ty["whole"]
    n = len(combos)
    comb = Comb(*X.CASES[case])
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
        if T % 200 == 0:
            log("   row %d / %d; arrows %d; checks failed %s" % (T, n, len(arrows), dict(bad)))
    arrows.sort()
    # (F4) connectivity
    nb = {T: [] for T in range(n)}
    for (a, b) in arrows:
        nb[a].append(b)
    seen = {ty["cover"]}
    dq = deque([ty["cover"]])
    while dq:
        u = dq.popleft()
        for v in nb[u]:
            if v not in seen:
                seen.add(v)
                dq.append(v)
    with gzip.open(os.path.join(X.DATA, "cartan_%s.json.gz" % case), "wt") as f:
        json.dump(dict(case=case, ntypes=n, whole=whole, arrows=arrows, c2=c2, c3=c3, checks=dict(bad),
                       connected=(len(seen) == n)), f)
    log("RESULT %s: %d types, arrows %d, sum [q^2] %d (pairs %d), sum [q^3] %d (pairs %d); checks failed %s; (F4) arrow "
        "quiver connected: %s (%d of %d types reached from the cover)" % (
            case, n, len(arrows), sum(c2.values()), len(c2), sum(c3.values()), len(c3), dict(bad), len(seen) == n,
            len(seen), n))


if __name__ == "__main__":
    main()
