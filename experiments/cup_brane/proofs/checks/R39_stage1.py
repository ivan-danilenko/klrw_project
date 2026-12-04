"""
R39 -- stage 1 of 39 (the local pipeline reproduces the stored relations), rechecked with my own comparison code:
39's relation output for a stored case (a 39_rel.py output file: {"res": {"T,V": {"m": middles, "r": rows}}}) against
the stored relations R31_data/rel_CASE.json.gz (klrw products of the stored canonical arrows), block by block:
equality of the row spaces over Q (own RREF with Fractions), no gauge, no rescaling; middles must agree; every stored
block must be present.  Control: one stored coefficient changed in a block with 0 < dim R < k must be detected.

    python3 R39_stage1.py CASE PATH_OF_39_OUTPUT [PATH ...]
"""
import os
import sys
import json
import gzip
import random
from fractions import Fraction
from collections import Counter

HERE = os.path.dirname(os.path.abspath(__file__))


def jload(p):
    op = gzip.open if p.endswith(".gz") else open
    with op(p, "rt") as f:
        return json.load(f)


def rref(rows, k):
    M = [[Fraction(x) for x in r] for r in rows]
    out = []
    r = 0
    for c in range(k):
        p = next((i for i in range(r, len(M)) if M[i][c] != 0), None)
        if p is None:
            continue
        M[r], M[p] = M[p], M[r]
        iv = 1 / M[r][c]
        M[r] = [x * iv for x in M[r]]
        for i in range(len(M)):
            if i != r and M[i][c] != 0:
                f = M[i][c]
                M[i] = [x - f * y for x, y in zip(M[i], M[r])]
        r += 1
    return [tuple(x) for x in M[:r]]


def dense(rows, Us):
    pos = {U: i for i, U in enumerate(Us)}
    out = []
    for row in rows:
        v = [Fraction(0)] * len(Us)
        for U, c in row:
            v[pos[int(U)]] = Fraction(c)
        out.append(v)
    return out


def main():
    case = sys.argv[1]
    res = {}
    for p in sys.argv[2:]:
        res.update(jload(p)["res"])
    st = jload(os.path.join(HERE, "R31_data", "rel_%s.json.gz" % case))
    stat = Counter()
    rnd = random.Random(3939)
    keys = sorted(set(st["mids"]) | set(st["rel"]))
    ctl_done = 0
    for key in keys:
        Us = sorted(int(u) for u in st["mids"][key])
        if key not in res:
            stat["stored block MISSING in 39's output"] += 1
            continue
        rec = res[key]
        if sorted(rec["m"]) != Us:
            stat["middles differ"] += 1
            continue
        k = len(Us)
        mine = rref([[Fraction(x) for x in r] for r in rec["r"]], k)
        theirs = rref(dense(st["rel"].get(key, []), Us), k)
        eq = mine == theirs
        stat["block row spaces equal over Q (kind %s): %s" % (rec.get("k"), eq)] += 1
        if not eq and stat["printed"] < 5:
            stat["printed"] += 1
            print("MISMATCH", key, Us, rec["r"], st["rel"].get(key))
        if 0 < len(theirs) < k and ctl_done < 200 and rnd.random() < 0.05:
            rows = dense(st["rel"][key], Us)
            j = next(j for j in range(k) if rows[0][j] != 0)
            rows[0][j] += 1
            stat["control (one stored coefficient +1) detected: %s" % (rref(rows, k) != mine)] += 1
            ctl_done += 1
    extra = set(res) - set(keys)
    stat["blocks in 39's output not in the stored file"] = len(extra)
    print("RESULT stage-1 recheck %s: %d stored blocks" % (case, len(keys)))
    for k_, v in sorted(stat.items()):
        print("   %8d  %s" % (v, k_))


if __name__ == "__main__":
    main()
