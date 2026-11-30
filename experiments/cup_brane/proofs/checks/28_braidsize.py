"""
28 -- size of klrw's braided complex BraidingFunctor(1)(C) without running it: the image of a state projective A e_s is
klrw's BraidedProjective, whose number of projectives depends only on the number n of black strands between the two red
strands (klrw.braided_projectives._component_rank_(n)); BraidingFunctor(1) replaces every projective of C by its image
(KLRWDerivedFunctor.on_complex: iterated cone).  Also: which of these braided projectives need klrw's homotopy corrections
for their own differential (StandardBraidedProjectives.needs_corrections -> perfect_complex_corrections.solve_system,
i.e. Gurobi), counted by the same rule as klrw.

    sage -python 28_braidsize.py 26_data/kosz26_A3_w2.json 22_data/brane_A3_w2.json.gz
"""
import os
import sys
import json
import gzip
from collections import Counter

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", "..", "..", ".."))
sys.path.insert(0, ROOT)
import sage.all  # noqa: F401,E402
from sage.combinat.root_system.cartan_type import CartanType  # noqa: E402
from klrw.braided_projectives import _component_rank_  # noqa: E402

CASES = {"A3_w2": ["A", 3], "A4_w2": ["A", 4], "D4_w1": ["D", 4], "A5_w2": ["A", 5], "D5_w1": ["D", 5], "A5_w3": ["A", 5],
         "D5_w5": ["D", 5]}


def states(path):
    op = gzip.open if path.endswith(".gz") else open
    d = json.load(op(path, "rt"))
    if d.get("format") == "22-brane-v1":
        ct = d["cartan"]
        return ct, [p["state"] for p in d["projectives"]]
    case = d.get("case") or "A3_w2"
    return CASES[case], [s["state"].split() for s in d["summands"]]


def needs_corrections(seq, cm):
    """klrw's rule (StandardBraidedProjectives.needs_corrections) on the colour sequence between the reds"""
    if len(seq) < 3:
        return False
    for i in range(1, len(seq) - 1):
        mid = seq[i]
        if any(cm[(c, mid)] < 0 for c in seq[:i]) and any(cm[(c, mid)] < 0 for c in seq[i + 1:]):
            return True
    return False


if __name__ == "__main__":
    for path in sys.argv[1:]:
        ct, sts = states(path)
        C = CartanType(ct)
        M = C.cartan_matrix()
        idx = list(C.index_set())
        cm = {(i, j): int(M[idx.index(i), idx.index(j)]) for i in idx for j in idx}
        tot = 0
        corr = 0
        ns = Counter()
        for st in sts:
            toks = [t if t[0] in "WV" else "V" + t for t in st]
            reds = [k for k, t in enumerate(toks) if t[0] == "W"]
            seq = [int(t[1:]) for t in toks[reds[0] + 1:reds[1]]]
            n = len(seq)
            ns[n] += 1
            tot += sum(sum(v) if isinstance(v, (tuple, list)) else v for v in _component_rank_(n).values())
            corr += needs_corrections(seq, cm)
        print("%s: %d projectives; black strands between the reds: %s; BraidingFunctor(1) would produce %d projectives; "
              "%d of the %d braided projectives need klrw's corrections (Gurobi)" % (
                  os.path.basename(path), len(sts), dict(sorted(ns.items())), tot, corr, len(sts)), flush=True)
