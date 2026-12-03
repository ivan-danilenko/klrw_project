"""
R37 -- compare the referee's coordinate matrices X (R37_data/rule_<tag>.jsonl, own code) with 37's stored ones
(37_data/rule_CASE.json.gz, read-only), pair by pair, up to a permutation of the columns (the delta = 2 cosets may be
listed in different orders).  Pure Python.

    python3 R37_cmpX.py CASE TAG
"""
import os
import sys
import json
import gzip
import itertools
from collections import Counter
from fractions import Fraction
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import R37_lib as L  # noqa: E402  (only open_jsonl)


def main():
    case, tag = sys.argv[1], sys.argv[2]
    theirs = json.load(gzip.open(os.path.join(HERE, "37_data", "rule_%s.json.gz" % case), "rt"))["rec"]
    st = Counter()
    for line in L.open_jsonl(os.path.join(HERE, "R37_data", "rule_%s.jsonl" % tag)):
        r = json.loads(line)
        key = "%d,%d" % (r["T"], r["V"])
        if key not in theirs:
            st["pair missing in 37's data"] += 1
            continue
        t = theirs[key]
        if t["U"] != r["U"]:
            st["different middles"] += 1
            continue
        A = [[Fraction(x) for x in row] for row in r.get("X", [])] if r["b"] else []
        B = [[Fraction(x) for x in row] for row in t["X"]] if t["X"] and t["X"][0] else []
        if not A and not B:
            st["b = 0 in both"] += 1
            continue
        b = len(A[0]) if A else 0
        if not B or len(B[0]) != b:
            st["different b"] += 1
            continue
        ok = any(all(A[i][j] == B[i][p[j]] for i in range(len(A)) for j in range(b))
                 for p in itertools.permutations(range(b))) if b <= 7 else None
        st["X equal up to column order" if ok else ("X DIFFERENT" if ok is False else "b > 7, not compared")] += 1
    print(case, tag, dict(st))


if __name__ == "__main__":
    main()
