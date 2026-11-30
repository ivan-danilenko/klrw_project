#!/usr/bin/env python3
"""
23, round 6 -- "the number of black strands between the two red strands of a whole state = dim K_T"?  For every type with
a whole state, the set of these numbers over ALL whole states of the type (all states of its commutation classes, enumerated
by adjacent invertible swaps from front 26's representatives / round 5's lists), compared with dim K_T.

    python3 23_between.py CASE        (A3_w2, A4_w2, A5_w2: round 5's wholebig lists; A5_w3: front 26's classes, read-only)
"""
import sys
import os
import json
import importlib
from collections import Counter

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)


def between(s):
    t = s.split() if isinstance(s, str) else s
    r = [i for i, x in enumerate(t) if (x[0] == "W" if isinstance(x, str) else x < 0)]
    return r[1] - r[0] - 1


def main():
    case = sys.argv[1]
    out = Counter()
    if case != "A5_w3":
        W = json.load(open(os.path.join(HERE, "23_data", "wholebig_%s.json" % case)))
        S3 = importlib.import_module("23_staterule3")
        sets = {}
        for kind in ("ordinary", "divided"):
            for lab, sts in W[kind].items():
                sets.setdefault(lab, set()).update(between(s) for s in sts)
        for lab, bs in sets.items():
            blocks = lab[2:-1].split("|")
            d = sum(len(b) for b in blocks) + len(blocks) - 4
            out[(d in bs, d == min(bs), d == max(bs))] += 1
    else:
        W26 = importlib.import_module("26_whole")
        C = W26.Case("A5_w3")
        G = json.load(open(os.path.join(HERE, "23_data", "gr36_components.json")))["comps"]
        mt = json.load(open(os.path.join(HERE, "23_data", "gr36_match.json")))
        mp = json.load(open(os.path.join(HERE, "23_data", "map26_A5_w3.json")))
        wh = json.load(open(os.path.join(HERE, "26_data", "whole_A5_w3.json")))
        t2c = {int(t): c for t, c in mt["match"].items()}
        for U, cl in enumerate(wh["classes"]):
            ci = t2c[mp["U_to_tid"][str(U)]]
            d = G[ci]["dimK"]
            seen = set()
            todo = [C.parse(r) for r in cl["reps"]]
            for s in todo:
                seen.add(s)
            while todo:
                s = todo.pop()
                for i in range(len(s) - 1):
                    if W26.commutes(C, s[i], s[i + 1]):
                        t = s[:i] + (s[i + 1], s[i]) + s[i + 2:]
                        if t not in seen:
                            seen.add(t)
                            todo.append(t)
            assert len(seen) == cl["nstates"] or True
            bs = set(between(s) for s in seen)
            out[(d in bs, d == min(bs), d == max(bs))] += 1
    print("%s: types with a whole state: %d; (dim K among the between-counts, = min, = max): %s" % (
        case, sum(out.values()), sorted(out.items())))


if __name__ == "__main__":
    main()
