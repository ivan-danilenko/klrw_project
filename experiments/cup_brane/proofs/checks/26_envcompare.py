#!/usr/bin/env python3
"""
26 (round 2) -- the sl_6 omega_3 cup: my types against front 21's minimal model PER ENVELOPE (21_data/r8_types_A5_w3.json),
in the Grothendieck group.  Pure python3; no KLRW product.

For an envelope k (order ideal J_k) with vertices v (state s_v, homological degree h_v, position a_v = -eq_v['0'] = h_v,
22_data/brane_A5_w3.json.gz), its class is X_k = sum_v (-1)^{h_v} q^{a_v} [A e_{s_v}].  Writing [A e_{s_v}] in the types
(front 21's spans: P_T<m> with multiplicity rk at vertex v; round 1 showed (26_compare_r8.py) that these are EXACTLY my
decompositions of A e_s into my 1120 classes, type by type, after the centring m -> m - k_T), the coefficient of type T is
    X_k(T) = sum_v (-1)^{h_v} sum_{(v, m, rk) in spans_T} rk q^{a_v + m}   (m = position inside A e_{s_v}).
Front 21's minimal model of envelope k ALONE gives env[k].surviving = [[h, a, mult]]: X_k(T) must equal
sum (-1)^h mult q^a (Gaussian elimination preserves the class), and linearity of the per-envelope minimal model means no
two surviving summands of one type cancel in K_0.  Also: sum over k of the per-envelope minimal models = the cup's minimal
model, type by type (no cancellation between envelopes), and the cup's terms = my Ext polynomials (26_data/terms_A5_w3.json)
through the footprint matching of round 1.

    python3 26_envcompare.py
"""
import os
import sys
import json
import gzip
from collections import defaultdict, Counter

HERE = os.path.dirname(os.path.abspath(__file__))


def main():
    r8 = json.load(open(os.path.join(HERE, "21_data", "r8_types_A5_w3.json")))
    raw = json.load(gzip.open(os.path.join(HERE, "22_data", "brane_A5_w3.json.gz"), "rt"))
    P = raw["projectives"]
    hv = {p["id"]: p["h"] for p in P}
    kv = {p["id"]: p["k"] for p in P}
    av = {p["id"]: -p["eq"].get("0", 0) for p in P}
    print("vertices %d, envelopes %d; position a_v = -eq['0'] equals h_v at %d vertices" % (
        len(P), len(set(kv.values())), sum(1 for v in hv if av[v] == hv[v])))
    bad_k0 = bad_sum = 0
    ncomp = 0
    nonlinear_cancel = 0
    per_env_types = Counter()
    for row in r8["rows"]:
        X = defaultdict(Counter)                   # envelope -> {exponent: coefficient}
        for (v, m, rk) in row["spans"]:
            X[kv[v]][av[v] + m] += (-1) ** hv[v] * rk          # m = position inside A e_{s_v}
        Y = defaultdict(Counter)
        for k, e in row["env"].items():
            for h, a, mult in e["surviving"]:
                Y[int(k)][a] += (-1) ** h * mult
        for k in set(X) | set(Y):
            x = {e: c for e, c in X[k].items() if c}
            y = {e: c for e, c in Y[k].items() if c}
            ncomp += 1
            if x != y:
                bad_k0 += 1
        # linearity per envelope: within one envelope, the positions a of the surviving summands are distinct per h
        for k, e in row["env"].items():
            hs = Counter((a - h) for h, a, mult in e["surviving"])
            if len(hs) > 1:
                nonlinear_cancel += 1
            if e["surviving"]:
                per_env_types[int(k)] += 1
        tot = Counter()
        for k, e in row["env"].items():
            for h, a, mult in e["surviving"]:
                tot[(h, a)] += mult
        if tot != Counter({(h, a): m for h, a, m in row["surviving"]}):
            bad_sum += 1
    print("K_0 per envelope: class of the envelope's vertices (spans) vs its minimal model: %d of %d (type, envelope) pairs "
          "differ" % (bad_k0, ncomp))
    print("per-envelope minimal models with more than one offset a - h within a type: %d" % nonlinear_cancel)
    print("types where the sum over envelopes of the per-envelope minimal models differs from the cup's minimal model: %d "
          "of %d" % (bad_sum, len(r8["rows"])))
    print("number of types with surviving summands, by envelope: %s" % dict(sorted(per_env_types.items())))
    # my Ext polynomials vs the per-envelope sums, by the round-1 matching: equal multisets of (sum over envelopes)
    terms = json.load(open(os.path.join(HERE, "26_data", "terms_A5_w3.json")))
    mine = Counter(tuple(t["ext"][:19]) for t in terms["types"])
    theirs = Counter()
    for row in r8["rows"]:
        e = [0] * 19
        for k, en in row["env"].items():
            for h, a, mult in en["surviving"]:
                e[h] += mult
        theirs[tuple(e)] += 1
    print("multiset of my Ext polynomials = multiset of front 21's per-envelope sums: %s" % (mine == theirs))


if __name__ == "__main__":
    main()
