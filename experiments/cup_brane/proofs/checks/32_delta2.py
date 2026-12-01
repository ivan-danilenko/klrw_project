"""
32 -- the braid part of B_2(T,T) for every WHOLE type (Lemma 32.0: a basis is indexed by the runs and by the double cosets
D of self-bijections of s_T with delta(D) = 2): enumeration and classification of the delta = 2 cosets, from the states alone
(26_data/terms_CASE.json; no product).  A coset is described by its off-diagonal run-to-run strand counts; its 'shape' lists,
for each colour that moves, the lengths of the two runs exchanging strands and the number of strands exchanged.
Also checks Lemma 32.0's count against [q^2] C'_TT computed by 26_terms (series of Lemma 26.1).

    sage -python 32_delta2.py CASE
"""
import os
import sys
import json
import time
import importlib
from collections import Counter, defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
W = importlib.import_module("26_whole")
CY = importlib.import_module("32_cycles")
T0 = time.time()


def main():
    case = sys.argv[1]
    C = W.Case(case)
    terms = json.load(open(os.path.join(HERE, "26_data", "terms_%s.json" % case)))
    types = terms["types"]
    whole = [C.parse(t["member"]) for t in types if t["member"]]
    shapes = Counter()
    ntypes = Counter()
    bad = 0
    ex = {}
    for s in whole:
        rid, runs = CY.run_index(s)
        dcs = CY.double_cosets(C, s, 2)
        d2 = [x for x in dcs if x[0] == 2]
        ntypes[len(d2)] += 1
        # Lemma 32.0 check: [q^2] G_ss from the brute-force series of 26_whole
        G = W.G_series(C, s, s, 1 + W.Nruns(s))
        if G.get(2, 0) != len(runs) + len(d2):
            bad += 1
        for (_, key, _) in d2:
            bycol = defaultdict(list)
            for (a, b), v in key:
                bycol[runs[a][0]].append((runs[a][2], runs[b][2], v))
            sh = tuple(sorted((len(v), tuple(sorted(v))) for c, v in bycol.items()))
            shapes[sh] += 1
            ex.setdefault(sh, C.fmt(s))
    print("%s: %d whole types; number of delta-2 cosets per type: %s" % (case, len(whole), sorted(ntypes.items())))
    print("Lemma 32.0 against [q^2]G_ss (26_whole.G_series): %d mismatches" % bad)
    print("shapes (per moving colour: (#off-diagonal entries, ((source run length, target run length, strands), ...))), counts, example:")
    for sh, n in sorted(shapes.items(), key=lambda x: -x[1]):
        print("   ", sh, n, "  e.g.", ex[sh])
    print("[%.1fs]" % (time.time() - T0))


if __name__ == "__main__":
    main()
