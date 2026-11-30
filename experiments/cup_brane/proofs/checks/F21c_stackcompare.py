#!/usr/bin/env python3
"""
F21c -- compare the regraded basic algebras of two blocks in low degree (21 section 12.1, observation on the two
triple-colour stacks).  Input: two output files of F21c_positivity.py --out (regraded_B1: dim Hom(P'_T, P'_T') in
regraded degree 1; regraded_X2gen: number of free Lambda-generators of Hom(P'_T, P'_T') in regraded degree 2).  Colour refinement (1-dimensional Weisfeiler-Leman) on the directed graph
with edge labels (dim B'_1, X'_2); different final colour histograms prove that no type bijection matches these labels;
equal histograms are only evidence of such a bijection (not a proof).

    python3 F21c_stackcompare.py POS1.json POS2.json
"""
import sys
import json
from collections import Counter, defaultdict


def graph(path):
    d = json.load(open(path))
    n = d["ntypes"]
    lab = defaultdict(lambda: [0, 0])
    for T, U, v in d["regraded_B1"]:
        lab[(T, U)][0] = v
    for T, U, v in d["regraded_X2gen"]:
        lab[(T, U)][1] = v
    out = defaultdict(list)
    inn = defaultdict(list)
    for (T, U), (a, b) in lab.items():
        if T == U:
            continue
        out[T].append((U, (a, b)))
        inn[U].append((T, (a, b)))
    loops = {T: tuple(lab[(T, T)]) for T in range(n)}
    return n, out, inn, loops


def refine(gs, rounds=30):
    cols = [{T: (loops[T],) for T in range(n)} for (n, out, inn, loops) in gs]
    for _ in range(rounds):
        new = []
        for (n, out, inn, loops), c in zip(gs, cols):
            new.append({T: (c[T], tuple(sorted((c[U], l) for U, l in out[T])), tuple(sorted((c[U], l) for U, l in inn[T])))
                        for T in range(n)})
        # canonical relabelling shared by both graphs
        allc = sorted(set(v for d in new for v in d.values()), key=repr)
        idx = {v: i for i, v in enumerate(allc)}
        new = [{T: idx[v] for T, v in d.items()} for d in new]
        if all(len(set(a.values())) == len(set(b.values())) for a, b in zip(new, cols)):
            cols = new
            break
        cols = new
    return cols


def main():
    gs = [graph(p) for p in sys.argv[1:3]]
    cols = refine(gs)
    hist = [Counter(c.values()) for c in cols]
    same = hist[0] == hist[1]
    print("types %d / %d; arrows (B'_1) %d / %d; colour classes after refinement %d / %d; histograms equal: %s" % (
        gs[0][0], gs[1][0], sum(a for d in (gs[0][1],) for T in d for U, (a, b) in d[T]),
        sum(a for d in (gs[1][1],) for T in d for U, (a, b) in d[T]), len(hist[0]), len(hist[1]), same))
    if not same:
        print("  colour classes with different sizes: %d" % sum(1 for k in set(hist[0]) | set(hist[1]) if hist[0][k] != hist[1][k]))


if __name__ == "__main__":
    main()
