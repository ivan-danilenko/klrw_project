"""
R16 -- independent re-count of 16 Sec. 2 "every component splits exactly": pure python on 15's JSON term records
(no 16_lib, no 12_lib).  For every first-order component (first_*.json; order-1 components of brane_*.json) with p
outermost in the left stack of S_{J'} and the right stack of S_J, every term is classified by the vertex membership of p
(source A/BL, target BR/C) and by the set of other elements whose strand changes state or label (X = only elements of J,
Y = only of K', 0 = none, mix = both).  Claim: no AC term, no mix term, no BB term with nothing else moving.

    python3 R16_split.py 15_data/*.json
"""
import json, sys, glob
from collections import Counter


def classify(terms, p, J, elems):
    J = set(J)
    K = set(elems) - J - {p}
    cnt = Counter()
    for t in terms:
        src, tgt, sig = t["source"], t["target"], t.get("sigma", {})
        a = {"A": "A", "BL": "B"}[src[p]]
        b = {"BR": "B", "C": "C"}[tgt[p]]
        others = set()
        for q in elems:
            if q == p:
                continue
            e = sig.get(q, q)
            if e != q or src[q] != tgt[e]:
                others.add(q)
        if not others:
            c = "0"
        elif others <= J:
            c = "X"
        elif others <= K:
            c = "Y"
        else:
            c = "mix"
        pex = sig.get(p, p) != p
        cnt[(a + b, c, pex)] += 1
    return cnt


def components(path):
    d = json.load(open(path))
    if "components" in d:
        elems = [q for q, _ in d["elements"]]
        ideals = {int(k): set(v) for k, v in d["ideals"].items()}
        for key, c in d["components"].items():
            if c.get("order") != 1 or not c.get("terms_list"):
                continue
            k, m = [int(z) for z in key.split("->")]
            (p,) = c["movers"]
            outer = d["chains"][str(k)][0][-1] == p and d["chains"][str(m)][1][-1] == p
            yield "%s:%s" % (d["tag"], key), p, sorted(ideals[m]), elems, c["terms_list"], outer
    elif "N_terms" in d and d.get("N_terms"):
        p, J = d["p"], d["J"]
        elems = sorted(d["N_terms"][0]["source"].keys(), key=lambda q: int(q[1:]))
        outer = d["chains"]["src"][0][-1] == p and d["chains"]["tgt"][1][-1] == p
        yield d["tag"], p, J, elems, d["N_terms"], outer


if __name__ == "__main__":
    tot = Counter()
    ncomp = nskip = nbad = 0
    for path in sys.argv[1:]:
        for tag, p, J, elems, terms, outer in components(path):
            if not outer:
                nskip += 1
                continue
            ncomp += 1
            c = classify(terms, p, J, elems)
            tot.update(c)
            bad = {k: v for k, v in c.items() if k[0] == "AC" or k[1] == "mix" or (k[0] == "BB" and k[1] == "0")
                   or (k[0] == "AB" and k[1] not in ("X", "0")) or (k[0] == "BC" and k[1] not in ("Y", "0"))}
            if bad:
                nbad += 1
                print("  %s p=%s: NOT split: %s" % (tag, p, bad))
    print("components with p outermost: %d (skipped, p not outermost: %d); not split: %d" % (ncomp, nskip, nbad))
    agg = Counter()
    for (sh, c, pex), v in tot.items():
        agg[(sh, c, "p exchanged" if pex else "")] += v
    for k in sorted(agg):
        print("   %-4s %-4s %-12s %d" % (k[0], k[1], k[2], agg[k]))
    print("total terms:", sum(tot.values()))
