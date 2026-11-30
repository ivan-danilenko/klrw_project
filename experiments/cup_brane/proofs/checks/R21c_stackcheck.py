#!/usr/bin/env python3
"""
R21c -- targeted second-prime check of a single envelope whose missing types were found at one prime only.

    python3 R21c_stackcheck.py ENV.json.gz AUTHOR_MISSING.json [--p P] [--seed S]

(1) rank of the trace form of Vbar' (referee's representation, prime P) at every vertex state, compared vertex by vertex
    with the author's sum over his types of m^2 (= his rank tau, by his certificate);
(2) at every state where the author found new types (rows with a 'block' key), decompose Ebar'(s) with the referee's
    code, probe every summand class (Lemma 11.4 in Vbar'), and look the result up among ALL the author's stored types by
    normalised spans (v, m - m0, rank); report how many of the author's new types are reproduced, with identical
    normalised survivors.
"""
import sys
import json
import gzip
import time
import random
import importlib
import os
from collections import defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
RC = importlib.import_module("R21c_cert")


def norm_rows(rows):
    out = {}
    for r in rows:
        if not r["spans"]:
            continue
        m0 = min(m for (_, m, _, _) in r["spans"])
        key = tuple(sorted((vi, m - m0, rk) for (vi, m, rk, _) in r["spans"]))
        out.setdefault(key, (tuple((h, a - m0, mm) for (h, a, mm) in r["surviving"]), r))
    return out


def main():
    a = sys.argv[1:]
    path, mpath = a[0], a[1]
    p = int(a[a.index("--p") + 1]) if "--p" in a else 2147483629
    seed = int(a[a.index("--seed") + 1]) if "--seed" in a else 99
    raw = json.load(gzip.open(path, "rt"))
    A = RC.Algebra(raw["cartan"], p, seed)
    B = RC.Brane(path, A)
    CV = RC.Coinv(A)
    d = json.load(open(mpath))
    stored = norm_rows(d["rows"])
    new_keys = set(norm_rows([r for r in d["rows"] if r.get("block")]))
    # (1) per-vertex trace ranks
    sq = defaultdict(int)
    for key, (surv, r) in stored.items():
        for (vi, m, rk, _) in r["spans"]:
            sq[vi] += rk * rk
    t0 = time.time()
    rk = {}
    for s in sorted(set(B.st)):
        rk[s] = RC.ebar_trace_rank(A, CV, s)[0]
    agree = sum(1 for v in range(B.nv) if rk[B.st[v]] == sq[v])
    print("TRACE RANKS at p = %d (referee's V'): equal to the author's sum m^2 at %d of %d vertices; totals %d vs %d  [%.0fs]"
          % (p, agree, B.nv, sum(rk[B.st[v]] for v in range(B.nv)), sum(sq.values()), time.time() - t0), flush=True)
    # (2) the states where the author found new types
    from collections import Counter
    cnt = Counter(r["probe"] for r in d["rows"] if r.get("block"))
    order = [s for s, _ in cnt.most_common()]
    top = int(a[a.index("--top") + 1]) if "--top" in a else len(order)
    sel = order[:top]
    expect = set()
    for key, (surv, r) in norm_rows([r for r in d["rows"] if r.get("block")]).items():
        if r["probe"] in sel:
            expect.add(key)
    states = [tuple(RC.tok(("W" + x[1:]) if x[0] == "W" else "V" + x) for x in s.split()) for s in sel]
    print("author's new types: %d, found at %d states; checking the %d states with most new types (%d new types)" % (
        len(new_keys), len(order), len(states), len(expect)), flush=True)
    P = RC.Prober(B)
    rnd = random.Random(seed + 7)
    found_new, found_any, surv_ok, surv_bad, unknown = set(), set(), set(), set(), 0
    for k, s in enumerate(states):
        cls, rkt, ok = RC.vbar_blocks(A, CV, s, rnd)
        for size, U, Cf in cls:
            res, fp, spans, m0 = P.run(s, U, Cf, CV=CV)
            if not fp:
                continue
            key = tuple(sorted((v, m - m0, r) for (v, m), r in spans.items()))
            surv = RC.summarise_row(res, m0)[3]
            if key in stored:
                found_any.add(key)
                if tuple(map(tuple, stored[key][0])) == tuple(map(tuple, surv)):
                    surv_ok.add(key)
                else:
                    surv_bad.add(key)
                if key in new_keys:
                    found_new.add(key)
            else:
                unknown += 1
        print("  [%d/%d] state %s: classes %s, decomposition ok %s; author's new types reproduced so far %d  [%.0fs]" % (
            k + 1, len(states), " ".join(("W%d" if kk == "r" else "%d") % c for kk, c in s), [c[0] for c in cls], ok,
            len(found_new), time.time() - t0), flush=True)
    print("  of the %d new types found by the author at these states, reproduced: %d" % (len(expect), len(found_new & expect)))
    print("STACKCHECK: author's new types reproduced %d of %d; distinct stored types matched %d (identical "
          "survivors %d, different %d); class probes matching NO stored type %d  [%.0fs]" % (len(found_new), len(new_keys),
                                                                               len(found_any), len(surv_ok), len(surv_bad), unknown,
                                                                               time.time() - t0), flush=True)


if __name__ == "__main__":
    main()
